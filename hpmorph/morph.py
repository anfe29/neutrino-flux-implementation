"""Binned N-dimensional moment morphing (Baak et al., arXiv:1410.7388).

Reference histograms sit on a tensor grid of configurations.  For a target
point theta:
  c_i(theta)  = product over dimensions of 1D Lagrange coefficients
                (= the Vandermonde solution of the paper on a grid);
  mu', sigma' = sum_i c_i mu_i, sum_i c_i sigma_i      (moments in u = log E);
  f(u)        = sum_i c_i a_i f_i(a_i u + b_i),  a_i = sigma_i / sigma',
                b_i = mu_i - a_i mu';
  N(theta)    = sum_i c_i N_i                          (yield, interpolated separately).
The binned version is exact for piecewise-linear CDFs: the content of bin
[u_k, u_k+1] is sum_i c_i [F_i(a_i u_k+1 + b_i) - F_i(a_i u_k + b_i)].
"""
from __future__ import annotations

import itertools

import numpy as np


def lagrange_1d(nodes, x):
    nodes = np.asarray(nodes, float)
    c = np.ones(len(nodes))
    for j in range(len(nodes)):
        for m in range(len(nodes)):
            if m != j:
                c[j] *= (x - nodes[m]) / (nodes[j] - nodes[m])
    return c


class Grid:
    """Tensor grid of configurations; points are enumerated in itertools.product order."""

    def __init__(self, axes):
        self.axes = [np.asarray(a, float) for a in axes]
        self.points = np.array(list(itertools.product(*self.axes)))

    def coeffs(self, x, anchor=None):
        """Tensor-product coefficients at x.

        Axes with three nodes use the quadratic through all three.  Axes with
        more nodes use a quadratic through three of them: by default the three
        nearest x (piecewise); with `anchor` given, the three centred on the
        node nearest the anchor, so a run's response is ONE smooth quadratic
        around its nominal configuration (no kinks where segments switch,
        exact central-difference derivatives at the nominal).
        """
        cs = []
        for k, (a, xi) in enumerate(zip(self.axes, x)):
            if len(a) <= 3:
                cs.append(lagrange_1d(a, xi))
            elif anchor is None:
                cs.append(piecewise_coeffs_1d(a, xi))
            else:
                j = int(np.clip(np.argmin(np.abs(a - anchor[k])) - 1, 0, len(a) - 3))
                c = np.zeros(len(a)); c[j:j + 3] = lagrange_1d(a[j:j + 3], xi)
                cs.append(c)
        out = cs[0]
        for c in cs[1:]:
            out = np.multiply.outer(out, c)
        return out.ravel()


def _cdf_at(F, t, u0, du):
    """Piecewise-linear CDF lookup. F: (..., nE+1) at uniform edges; t: same leading shape + (nE+1,)."""
    nE = F.shape[-1] - 1
    pos = np.clip((t - u0) / du, 0.0, nE)
    i = np.minimum(np.floor(pos).astype(int), nE - 1)
    frac = pos - i
    lo = np.take_along_axis(F, i, axis=-1)
    hi = np.take_along_axis(F, i + 1, axis=-1)
    return lo + frac * (hi - lo)


def vertical(refs, c):
    """Bin-by-bin polynomial interpolation: sum_i c_i H_i.  refs: (C, R, nE)."""
    return np.tensordot(c, refs, axes=(0, 0))


def moment_morph(refs, c, u_edges, min_yield=0.0):
    """refs: (C, R, nE) reference histograms in uniform-u bins; c: (C,) coefficients.

    Rows with any empty reference, or a non-positive interpolated width,
    fall back to vertical interpolation (reported in the second return value).
    """
    C, R, nE = refs.shape
    u0, du = u_edges[0], u_edges[1] - u_edges[0]
    uc = 0.5 * (u_edges[1:] + u_edges[:-1])
    N = refs.sum(-1)                                     # (C, R)
    ok = (N > min_yield).all(0)
    with np.errstate(invalid="ignore", divide="ignore"):
        pdf = np.where(N[..., None] > 0, refs / N[..., None], 0.0)
    mu = (pdf * uc).sum(-1)
    sig = np.sqrt(np.clip((pdf * uc ** 2).sum(-1) - mu ** 2, 0, None) + du ** 2 / 12)
    mu_t = c @ mu                                       # (R,)
    sig_t = c @ sig
    ok &= sig_t > 0
    N_t = c @ N
    F = np.concatenate([np.zeros((C, R, 1)), np.cumsum(pdf, -1)], -1)   # (C, R, nE+1)
    with np.errstate(invalid="ignore", divide="ignore"):
        a = np.where(ok, sig / np.where(ok, sig_t, 1.0), 1.0)          # (C, R)
    b = mu - a * mu_t
    t = a[..., None] * u_edges[None, None, :] + b[..., None]           # (C, R, nE+1)
    Ft = _cdf_at(F, t, u0, du)
    shape = np.diff(Ft, axis=-1)                                       # (C, R, nE)
    out = N_t[:, None] * np.tensordot(c, shape, axes=(0, 0))
    out[~ok] = vertical(refs[:, ~ok], c)
    return out, ~ok


def morph_kernel(T_refs, c, u_edges, method="moment", neff=None, min_neff=1000.0):
    """T_refs: (C, n_rows, n_det, nE) -> (n_rows, n_det, nE).

    method = "moment"   : moment morph every row
             "vertical" : bin-by-bin interpolation
             "hybrid"   : moment morph rows whose smallest effective number of entries over the
                          references (neff, shape (n_rows, n_det)) is >= min_neff, vertical elsewhere.
                          Moments of sparse rows are noisy, and a noisy shift-and-stretch adds noise.
    """
    C, R, D, nE = T_refs.shape
    flat = T_refs.reshape(C, R * D, nE)
    if method == "moment":
        out, _ = moment_morph(flat, c, u_edges)
    elif method == "vertical":
        out = vertical(flat, c)
    elif method == "hybrid":
        if neff is None:
            raise ValueError("hybrid needs neff from build_kernel(..., return_neff=True)")
        use = (np.asarray(neff).reshape(R * D) >= min_neff)
        out = vertical(flat, c)
        if use.any():
            out[use] = moment_morph(flat[:, use], c, u_edges)[0]
    else:
        raise ValueError(method)
    return np.clip(out, 0.0, None).reshape(R, D, nE)


def piecewise_coeffs_1d(nodes, x):
    """Quadratic Lagrange coefficients on the three nodes nearest x (zeros elsewhere).

    Use for grids with more than three nodes on an axis: a single high-order
    polynomial through all of them oscillates.
    """
    nodes = np.asarray(nodes, float)
    if len(nodes) <= 3:
        return lagrange_1d(nodes, x)
    j = int(np.clip(np.searchsorted(nodes, x) - 1, 0, len(nodes) - 3))
    if j + 3 < len(nodes) and abs(x - nodes[j]) > abs(x - nodes[j + 3]):
        j += 1
    c = np.zeros(len(nodes))
    c[j:j + 3] = lagrange_1d(nodes[j:j + 3], x)
    return c
