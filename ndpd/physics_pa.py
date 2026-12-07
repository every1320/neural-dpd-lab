"""Physics-based (behavioural) PA models with known ground truth.

Wiener-Hammerstein structure: input FIR -> static AM/AM (Rapp) + AM/PM (Saleh)
-> output FIR. Implemented in torch so DPDs can be trained through them, and
defined for any drive level (unlike a data-driven twin, which is only valid
inside the measured amplitude range).
"""
import numpy as np
import torch

from .models import c2t, t2c


class PhysicsPA:
    def __init__(self, name, p, a_sat, am_pm_deg, h_in, h_out, desc="", trap=None):
        self.name, self.p, self.a_sat = name, p, a_sat
        # trap = (depth, capture_coef, release_coef): GaN charge-trapping style long-term memory.
        # A slow state s follows the envelope power (fast capture, slow release) and reduces gain.
        self.trap = trap
        self.alpha = np.radians(am_pm_deg)   # AM/PM at |x| = 1 (approx)
        self.h_in = np.asarray(h_in, complex)
        self.h_out = np.asarray(h_out, complex)
        self.desc = desc

    @staticmethod
    def _fir(z, h):
        """z: (..., T, 2) real; h complex taps."""
        out = torch.zeros_like(z)
        for d, c in enumerate(h):
            zr, zi = z[..., 0], z[..., 1]
            if d > 0:
                zr = torch.nn.functional.pad(zr, (d, 0))[..., :-d]
                zi = torch.nn.functional.pad(zi, (d, 0))[..., :-d]
            out[..., 0] += c.real * zr - c.imag * zi
            out[..., 1] += c.real * zi + c.imag * zr
        return out

    def _trap_state_torch(self, p):
        depth, ac, ar = self.trap
        s = torch.zeros_like(p[..., 0])
        out = []
        for t in range(p.shape[-1]):
            d = p[..., t] - s
            s = s + torch.where(d > 0, ac * d, ar * d)
            out.append(s)
        return torch.stack(out, -1)

    def _trap_state_np(self, p):
        depth, ac, ar = self.trap
        s, out = 0.0, np.empty_like(p)
        for t, pt in enumerate(p):
            d = pt - s
            s += (ac if d > 0 else ar) * d
            out[t] = s
        return out

    def torch_forward(self, z, trap_state=None):
        z = self._fir(z, self.h_in)
        a = torch.sqrt(z[..., 0] ** 2 + z[..., 1] ** 2 + 1e-12)
        if self.trap is not None:
            s = trap_state if trap_state is not None else self._trap_state_torch(a ** 2)
            k = 1.0 / (1.0 + self.trap[0] * s)   # trapped charge lowers gain; always > 0
            z = z * k[..., None]
            a = a * k
        g = 1.0 / (1 + (a / self.a_sat) ** (2 * self.p)) ** (1 / (2 * self.p))     # Rapp
        ph = self.alpha * 2 * a ** 2 / (1 + a ** 2)                                 # Saleh-type AM/PM
        c, s = torch.cos(ph), torch.sin(ph)
        zr, zi = z[..., 0] * g, z[..., 1] * g
        z = torch.stack([zr * c - zi * s, zr * s + zi * c], -1)
        return self._fir(z, self.h_out)

    @torch.no_grad()
    def __call__(self, x):
        z = c2t(x)[None]
        st = None
        if self.trap is not None:  # fast numpy recurrence for long sequences
            zi = self._fir(z, self.h_in)
            p = (zi[..., 0] ** 2 + zi[..., 1] ** 2).numpy()[0]
            st = torch.tensor(self._trap_state_np(p), dtype=torch.float32)[None]
        return t2c(self.torch_forward(z, st)[0])


def _taps(main, *rest):
    h = np.array([main, *rest], complex)
    return h / np.sum(h)   # unity DC gain


PHYSICS_PAS = {
    "PHY-GaAs": PhysicsPA("PHY-GaAs", p=3.0, a_sat=0.95, am_pm_deg=6,
                          h_in=_taps(1, 0.10 * np.exp(1j * 0.3)), h_out=_taps(1, 0.05),
                          desc="GaAs-like: sharp compression, small AM/PM, weak memory"),
    "PHY-GaN": PhysicsPA("PHY-GaN", p=1.1, a_sat=1.3, am_pm_deg=22,
                         h_in=_taps(1, 0.25 * np.exp(-1j * 0.6), 0.08), h_out=_taps(1, 0.15 * np.exp(1j * 0.4)),
                         desc="GaN/Doherty-like: soft early compression, strong AM/PM, moderate memory"),
    "PHY-LDMOS": PhysicsPA("PHY-LDMOS", p=1.8, a_sat=1.1, am_pm_deg=12,
                           h_in=_taps(1, 0.22 * np.exp(1j * 0.9), 0.10, 0.05), h_out=_taps(1, 0.10, 0.04 * np.exp(-1j * 0.5)),
                           desc="LDMOS-like: medium compression, strong memory effects"),
    "PHY-GaN-Trap": PhysicsPA("PHY-GaN-Trap", p=1.1, a_sat=1.3, am_pm_deg=22,
                              h_in=_taps(1, 0.25 * np.exp(-1j * 0.6), 0.08), h_out=_taps(1, 0.15 * np.exp(1j * 0.4)),
                              trap=(0.9, 0.5, 0.03),
                              desc="PHY-GaN plus charge-trapping long-term memory (fast capture, ~33-sample release)"),
}
