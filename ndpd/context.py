"""Shared experiment context: which PA a DPD is trained through, and which PA grades it."""
import os

import numpy as np
import torch

from .data import ROOT, load_dataset
from .models import GRUNet, c2t, dac_limit, run_seq

MOD = os.path.join(ROOT, "models")
RES = os.path.join(ROOT, "results")
FIG = os.path.join(ROOT, "figures")
for p in (MOD, RES, FIG):
    os.makedirs(p, exist_ok=True)

TWINS = {"train": dict(hidden=24, dense=True, seed=0), "eval": dict(hidden=40, dense=False, seed=1)}
DAC_LIMIT = 1.0   # DAC full scale = largest measured input amplitude


def build_twin(kind):
    c = TWINS[kind]
    torch.manual_seed(c["seed"])
    return GRUNet(c["hidden"], dense=c["dense"])


def load_twin(ds, kind):
    m = build_twin(kind)
    m.load_state_dict(torch.load(os.path.join(MOD, f"twin_{kind}_{ds}.pt")))
    m.eval()
    for p in m.parameters():
        p.requires_grad_(False)
    return m


class Ctx:
    """Bundle for one PA.

    train_pa_torch : differentiable PA used to *train* DPDs (always a learned twin)
    train_pa_np    : same, numpy in/out (for GMP-ILA iterations)
    eval_pa_np     : PA used to *score* DPDs: independent eval-twin for measured PAs,
                     the exact physics model for PHY-* PAs
    """

    def __init__(self, ds):
        self.d = load_dataset(ds)
        self.name, self.fs, self.spec = ds, self.d["fs"], self.d["spec"]
        tw = load_twin(ds, "train")
        self.train_twin = tw
        self.train_pa_torch = tw
        self.train_pa_np = lambda u: run_seq(tw, u)
        if ds.startswith("PHY-"):
            self.eval_pa_np = self.d["true_pa"]
            self.eval_kind = "exact physics model"
        else:
            ev = load_twin(ds, "eval")
            self.eval_pa_np = lambda u: run_seq(ev, u)
            self.eval_kind = "independent eval-twin (GRU-40)"
        self.limit = DAC_LIMIT

    def apply(self, dpd, x, drive_db=0.0, pa=None, limit=None):
        """Scale x by drive, predistort, DAC-limit, run through PA. dpd may be None/GMP/torch."""
        pa = pa or self.eval_pa_np
        limit = self.limit if limit is None else limit
        xs = x * 10 ** (drive_db / 20)
        if dpd is None:
            u = xs
        elif isinstance(dpd, torch.nn.Module):
            u = run_seq(dpd, xs)
        else:
            u = dpd(xs)
        u = dac_limit(u, limit)
        return xs, u, pa(u)
