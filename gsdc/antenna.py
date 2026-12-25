"""Step 5: how the antenna of each phone model shifts the carrier phase.

It depends on the direction of the satellite in car axes, and it is learned from the training trips,
always without the drive being solved.
"""

import os
import pickle

import numpy as np
import scipy.linalg

from . import config
from .common import Renu, ecef2llh, trips
from .float_solver import NEG, prepare
from .observations import georange, to_car, wavelengths

# Bands (GPS and Galileo signals of each one), band of each signal and degree of the polynomials
BANDS = {"L1": ((0,), (3,)), "L5": ((1,), (4,))}
BSIG = {0: "L1", 3: "L1", 1: "L5", 4: "L5"}
DEG = 4

# Drives whose ground truth is not reliable
BAD = "2023-09-07-22-48-us-ca-routebc2", "2023-09-07-22-47-us-ca-routebc2"

# Training trips with the phone in another slot of the holder: real position minus ground truth
# (forward, right, up) in meters
OFFS = {
    "2021-04-26-23-38-us-ca-mtv-h__mi8": (-0.02, 0.14, 0.0),
    "2021-04-26-23-38-us-ca-mtv-h__sm-g988b": (0.04, -0.12, 0.0),
    "2021-08-24-20-32-us-ca-mtv-h__pixel5": (0.0, -0.14, 0.0),
    "2021-08-24-20-32-us-ca-mtv-h__pixel4": (0.0, 0.14, 0.0),
    "2022-01-11-18-48-us-ca-mtv-n__mi8": (-0.02, 0.14, 0.0),
    "2022-01-11-18-48-us-ca-mtv-n__pixel5": (0.0, -0.14, 0.0),
    "2022-02-24-18-29-us-ca-lax-o__mi8": (-0.04, 0.14, 0.0),
}

# Similar phone models, used together, and days after which a trip counts half
FAM = {
    "pixel5a": ("pixel5a", "pixel5"),
    "pixel7": ("pixel7", "pixel7pro"),
    "xiaomimi8": ("mi8",),
    "pixel4xl": ("pixel4xl", "pixel4"),
    "pixel4": ("pixel4", "pixel4xl"),
}
TAU = 120.0


def phi(U, L=DEG):
    """Polynomials of the direction U, up to degree L."""
    x, y, z = U[..., 0], U[..., 1], U[..., 2]
    f = (
        [x**a * y**b for a in range(L + 1) for b in range(L + 1 - a)]
        + [z * x**a * y**b for a in range(L) for b in range(L - a)]
    )
    return np.stack(f, -1)


def accumulate(name):
    """What a training trip adds to the fit: its phase minus the one at the true position."""
    r = prepare(name)
    c = r["c"]
    ph = r["phone"]
    st = r["st"]
    out = {}
    if len(c["sta"]) == 0:
        return name, out
    gt = r["gt"]
    ok = np.isfinite(gt[:, 0])
    x = np.where(ok[:, None], gt, np.nanmedian(gt, 0))
    rho, u = georange(r["sp"], x)
    lam = wavelengths(r["sig"])
    Y = (((-1.0 if ph in NEG else 1.0) * r["L"] + c["dts"] - c["trop"] - rho)[None] - c["bL"]) / lam
    y = Y[0].copy()
    for i in range(1, len(Y)):
        q = ~np.isfinite(y).any(0)
        y[:, q] = Y[i][:, q]
    la, lo, _ = ecef2llh(x[ok][0])
    e = u @ Renu(la, lo).T
    B = np.nan_to_num(to_car(e, np.radians(np.nan_to_num(r["bear"]))).astype(np.float32))
    of = OFFS.get(name.split("__", 1)[1])
    if of is not None:
        y = y + B @ np.array(of) / lam
    g0 = (
        ok[:, None]
        & np.isfinite(y)
        & ((st & 7) == 1)
        & (r["el"] > 12)
        & (r["cn"] > 25)
        & (r["speed"] > 3)[:, None]
    )
    if ph != "mi8" and (not ph.startswith(("sm-a", "samsunga"))):
        g0 &= (st & 8) > 0
    for b, gg in BANDS.items():
        A = G = 0
        N = 0
        for ss in gg:
            m = np.isin(r["sig"], ss)
            if m.sum() < 3:
                continue
            g = g0[:, m]
            k = np.flatnonzero(g.sum(1) >= 3)
            if len(k) < 10:
                continue
            z = np.exp(2j * np.pi * np.nan_to_num(y[:, m][k])) * g[k]
            P = phi(B[:, m][k].astype(float))
            w = g[k] * 1.0
            nn = w.sum(1)
            a = np.einsum("ks,ksj->kj", z, P)
            A = A + a.T @ (a.conj() / nn[:, None])
            G = G + np.einsum("ksi,ksj->ij", P * w[..., None], P)
            N += int(nn.sum())
        if N:
            out[b] = A, G, N
    return name, out


_sums = None


def _day(d):
    """Days since 2020."""
    return float((np.datetime64(d[:10]) - np.datetime64("2020-01-01")).astype(int))


def get(phone, band, drive):
    """Coefficients of the pattern of a phone, learned from every drive but this one."""
    global _sums
    if _sums is None:
        with open(os.path.join(config.WORK, "antenna.pkl"), "rb") as f:
            _sums = pickle.load(f)
    A = G = 0
    N = 0
    day = _day(drive)
    for i, fam in enumerate(FAM.get(phone, (phone,))):
        for n, o in _sums.items():
            _, d, p = n.split("__")
            if p != fam or d == drive or d in BAD or (band not in o):
                continue
            w = (1.0 if i == 0 else 0.3) * (1 / (1 + (abs(_day(d) - day) / TAU) ** 2) + 0.003)
            A = A + w * o[band][0]
            G = G + w * o[band][1]
            N += w * o[band][2]
    if N < 30:
        return None

    # The pattern that makes all the satellites agree best is the largest eigenvector
    n = len(G)
    w, V = scipy.linalg.eigh(
        (A + A.conj().T) / 2, G + 3e-3 * np.trace(G) / n * np.eye(n), subset_by_index=[n - 1, n - 1]
    )
    return V[:, 0] / np.sqrt(np.real(V[:, 0].conj() @ G @ V[:, 0]) / N)


def run():
    """Sums of every training trip, ready for get()."""
    sums = dict(config.parallel(accumulate, trips("train")))
    with open(os.path.join(config.WORK, "antenna.pkl"), "wb") as f:
        pickle.dump(sums, f)
