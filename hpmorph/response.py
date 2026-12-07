"""Toy interaction + detector response: true neutrino energy -> reconstructed energy.

E_rec = s * E * (1 - m) * (1 + eps)
  m    missing-energy fraction, a mixture:
         'QE-like'   (probability q(E)):      m ~ N(0.02, 0.02)
         'non-QE'    (probability 1 - q(E)):  m ~ N(mu_m, 0.08)     (neutrons, pi absorption, binding)
         optional unmodelled component f_x of non-QE events: m ~ N(0.5, 0.10)  (e.g. pi absorption)
       q(E) = sigmoid(q0(E) + dq),  q0 falls from ~0.8 at 0.5 GeV to ~0.3 at 5 GeV
  s    calorimetric energy scale
  eps  resolution, N(0, res_scale * (0.05 + 0.10 / sqrt(E)))
The SAME response applies at every near-detector position and at the far detector: the PRISM premise
(one detector technology, moved off axis).  Reconstructed energy uses the same binning as true energy.

Parameters theta (standard normal):  s = 1 + 0.02 t0;  mu_m = 0.15 + 0.05 t1;  dq = 0.5 t2;
res_scale = exp(0.2 t3).  R(theta) is a (NE_rec, NE_true) matrix; columns sum to the fraction of events
reconstructed inside the binning range.
"""
from __future__ import annotations

import numpy as np
from scipy.special import expit
from scipy.stats import norm

from . import beamline as bl

NP = 4
NAMES = ("energy scale", "non-QE missing energy", "QE fraction (logit)", "resolution")
EDGES = bl.E_EDGES
NE = bl.NE


def _q0(E):
    return 1.39 - 2.2 * np.log10(E / 0.5)


def physical(t):
    t = np.asarray(t, float)
    return 1 + 0.02 * t[0], 0.15 + 0.05 * t[1], 0.5 * t[2], np.exp(0.2 * t[3])


def matrix(t, f_extra=0.0, n_sub=5, n_m=48):
    s, mu, dq, rs = physical(t)
    R = np.zeros((NE, NE))
    lo, hi = EDGES[:-1], EDGES[1:]
    for j in range(NE):
        Es = np.exp(np.linspace(np.log(lo[j]), np.log(hi[j]), n_sub + 2)[1:-1])     # sub-points in the true bin
        for E in Es:
            q = expit(_q0(E) + dq)
            res = rs * (0.05 + 0.10 / np.sqrt(E))
            comps = [(q, 0.02, 0.02), ((1 - q) * (1 - f_extra), mu, 0.08)]
            if f_extra > 0:
                comps.append(((1 - q) * f_extra, 0.5, 0.10))
            for wgt, mm, sm in comps:
                mg = np.linspace(max(mm - 3.5 * sm, -0.05), min(mm + 3.5 * sm, 0.95), n_m)
                pm = norm.pdf(mg, mm, sm); pm /= pm.sum()
                mean = s * E * (1 - mg)                                   # (n_m,)
                cdf = norm.cdf((EDGES[None, :] / mean[:, None] - 1) / res)  # (n_m, NE+1)
                R[:, j] += wgt / n_sub * (pm[:, None] * np.diff(cdf, axis=1)).sum(0)
    return R


class Response:
    """theta -> block response over ndet detector positions, with finite-difference derivatives (cached)."""

    def __init__(self, ndet, f_extra=0.0, eps=0.05):
        self.ndet, self.f_extra, self.eps = ndet, f_extra, eps
        self._cache = {}

    def single(self, t):
        key = tuple(np.round(np.asarray(t, float), 10))
        if key not in self._cache:
            R = matrix(t, self.f_extra)
            dR = []
            for i in range(NP):
                e = np.zeros(NP); e[i] = self.eps
                dR.append((matrix(np.asarray(t) + e, self.f_extra) - matrix(np.asarray(t) - e, self.f_extra)) / (2 * self.eps))
            if len(self._cache) > 64:
                self._cache.clear()
            self._cache[key] = (R, dR)
        return self._cache[key]

    def __call__(self, t):
        R, dR = self.single(t)
        if self.ndet == 1:
            return R, dR
        I = np.eye(self.ndet)
        return np.kron(I, R), [np.kron(I, d) for d in dR]
