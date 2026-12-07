"""Flux release: what a facility publishes, and how a joint analysis assembles it.

A release is responses plus priors, not a covariance matrix:
  nominal       (R, nb)            flux per run at its nominal configuration
  J_nu          (R, nb, n_nu)      response to the SHARED hadron-production basis (ids in nu_ids)
  b, H          (R, nb, P), (R, nb, P, P)  response to the facility's beam parameters
  sigma_common, sigma_run          the facility's beam-parameter priors (shared / per run)
  C_stat        (R*nb, R*nb)       bootstrap MC-statistical covariance (within the facility)
  var_interp    (R, nb)            interpolation variance
  database      hadron-production database version the responses were made with

`assemble` builds the joint mean and covariance for any set of releases.
Hadron-production correlations between facilities come only from shared
nu ids; beam-parameter correlations only within a facility; MC statistics
only between runs that reuse the same simulated hadrons.  A consumer can
change the beam priors without touching the simulation, because the
response (b, H) is stored, not the covariance.
"""
from __future__ import annotations

import json

import numpy as np

from .joint import theta_moments

ARRAYS = ("det_x", "E_edges", "theta0", "sigma_common", "sigma_run", "nominal", "J_nu", "b", "H",
          "C_stat", "var_interp")
META = ("facility", "geometry", "run_names", "param_names", "nu_ids", "database", "mc")


def save(rel, path):
    meta = {k: rel[k] for k in META}
    np.savez_compressed(path, meta=json.dumps(meta), **{k: rel[k] for k in ARRAYS})


def load(path):
    z = np.load(path, allow_pickle=False)
    rel = json.loads(str(z["meta"]))
    rel.update({k: z[k] for k in ARRAYS})
    return rel


def assemble(releases, sigma_overrides=None, include=("nu", "theta", "stat", "interp")):
    """Joint mean and covariance over all runs of all releases.

    sigma_overrides: optional {facility: (sigma_common, sigma_run)} to re-evaluate the beam
                     block with different priors, without re-simulating.
    include:         which components to add to the total.
    Returns dict(labels, mu, nominal, mean_shift, J_nu, nu_ids, C (total), parts{name: C}).
    """
    dbs = {r["database"] for r in releases}
    if len(dbs) != 1:
        raise ValueError(f"releases were made with different hadron-production databases: {dbs}")
    ids = releases[0]["nu_ids"]
    for r in releases[1:]:
        if r["nu_ids"] != ids:
            raise ValueError("nu bases differ; re-fold with the same database before combining")

    labels, nominal, shifts, Js, offsets = [], [], [], [], []
    blocks_theta, blocks_stat, var_int = [], [], []
    start = 0
    for rel in releases:
        R, nb = rel["nominal"].shape
        sc, sr = (sigma_overrides or {}).get(rel["facility"], (rel["sigma_common"], rel["sigma_run"]))
        S = [[np.diag(np.asarray(sc) ** 2) + (np.diag(np.asarray(sr) ** 2) if a == b else 0)
              for b in range(R)] for a in range(R)]
        mean, cov = theta_moments(list(rel["b"]), list(rel["H"]), S)
        Ct = np.block([[cov[a, b] for b in range(R)] for a in range(R)])
        blocks_theta.append((start, Ct))
        blocks_stat.append((start, rel["C_stat"]))
        for a in range(R):
            for d, x in enumerate(rel["det_x"]):
                for e in range(len(rel["E_edges"]) - 1):
                    labels.append((rel["facility"], rel["run_names"][a], float(x), e))
            nominal.append(rel["nominal"][a]); shifts.append(mean[a]); Js.append(rel["J_nu"][a])
            var_int.append(rel["var_interp"][a])
        offsets.append((rel["facility"], start, start + R * nb))
        start += R * nb

    n = start
    nominal = np.concatenate(nominal); shifts = np.concatenate(shifts)
    J = np.concatenate(Js, 0)
    parts = {"nu": J @ J.T, "theta": np.zeros((n, n)), "stat": np.zeros((n, n)),
             "interp": np.diag(np.concatenate(var_int))}
    for s0, C in blocks_theta:
        parts["theta"][s0:s0 + C.shape[0], s0:s0 + C.shape[0]] = C
    for s0, C in blocks_stat:
        parts["stat"][s0:s0 + C.shape[0], s0:s0 + C.shape[0]] = C
    C = sum(parts[k] for k in include)
    mu = nominal + (shifts if "theta" in include else 0.0)
    return dict(labels=labels, mu=mu, nominal=nominal, mean_shift=shifts, J_nu=J, nu_ids=ids,
                C=C, parts=parts, offsets=offsets)
