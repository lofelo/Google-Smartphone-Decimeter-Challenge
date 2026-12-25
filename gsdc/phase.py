"""Carrier phase of the phone minus that of the base stations: the fine ruler of ambiguity.py."""

import numpy as np

from . import antenna
from .float_solver import NEG
from .observations import wavelengths

# Signals that share the same phase clock
BND = {0: 0, 3: 0, 7: 0, 1: 1, 4: 1, 8: 1, 6: 1, 5: 2, 2: 3}

# Phones whose Galileo phase is half a cycle off, and the Galileo signals
HALF = "pixel4", "pixel4xl"
GALS = 3, 4


def cmode(d, ok):
    """Most common value of each row (cycles), how many are close to it and how many are not NaN."""
    z = np.exp(2j * np.pi * np.nan_to_num(d)) * ok
    m = np.angle(z.sum(1))
    for _ in range(8):
        r = np.angle(z * np.exp(-1j * m)[:, None])
        ww = np.exp(-(r / 0.7) ** 2) * ok
        m = np.angle((z * ww).sum(1))
    r = np.angle(z * np.exp(-1j * m)[:, None]) / 2 / np.pi
    g = (np.abs(r) < 0.12) & ok
    return m / 2 / np.pi, g.sum(1), ok.sum(1)


def network(c, sig, nmax=3, p=1.5, off=4.0):
    """Phase of the base stations (cycles), aligned with each other and averaged."""
    lam = wavelengths(sig)
    bL = c["bL"][:nmax] / lam
    km = c["km"][:nmax]
    bn = np.array([BND.get(int(s), 9) for s in sig])
    n, K, S = bL.shape
    if n == 0:
        return np.full((K, S), np.nan)
    acc = np.zeros((K, S))
    W = np.zeros((K, S))
    for i in range(n):
        b = bL[i].copy()
        fin = np.isfinite(b)
        if not fin.any():
            continue
        wi = 1 / (km[i] + off) ** p
        if W.max() > 0:
            ref = np.where(W > 0, acc / np.maximum(W, 1e-12), np.nan)
            for q in np.unique(bn):
                m = bn == q
                ok = fin[:, m] & np.isfinite(ref[:, m])
                mo, ng, nt = cmode(b[:, m] - ref[:, m], ok)
                good = (ng >= 3) & (ng >= 0.6 * nt)
                if good.sum() < 5:
                    b[:, m] = np.nan
                    continue
                u = np.unwrap(2 * np.pi * mo[good]) / 2 / np.pi
                mi = np.interp(np.arange(K), np.flatnonzero(good), u)
                b[:, m] -= mi[:, None]
            N = np.round(b - ref)
            e = b - N - ref
            b = np.where(np.isfinite(ref), np.where(np.abs(e) < 0.25, b - N, np.nan), b)
            fin = np.isfinite(b)
        acc += np.where(fin, np.nan_to_num(b), 0) * wi
        W += fin * wi
    return np.where(W > 0, acc / np.maximum(W, 1e-12), np.nan)


def rover(r):
    """Phase of the phone minus the base stations (m): distance + clock + whole cycles."""
    sg = -1.0 if r["phone"] in NEG else 1.0
    return (
        sg * r["L"]
        + r["c"]["dts"]
        - r["c"]["trop"]
        - network(r["c"], r["sig"]) * wavelengths(r["sig"])
    )


def valid(r, y, elmin=10.0, cnmin=20.0):
    """Phase observations that can be trusted."""
    st = r["st"]
    ok = np.isfinite(y) & ((st & 1) == 1) & ((st & 2) == 0) & (r["el"] > elmin) & (r["cn"] > cnmin)

    # Most phones tell whether the half cycle is solved
    if r["phone"] not in ("mi8", "xiaomimi8") and (not r["phone"].startswith(("sm-a", "samsunga"))):
        ok &= (st & 8) > 0
    return ok


def pattern(r, B):
    """Antenna pattern (complex) for the directions B in car axes, and which signals have one."""
    drive = r["name"].split("__")[1]
    F = np.ones(B.shape[:2], complex)
    has = np.zeros(B.shape[1], bool)
    for b in ("L1", "L5"):
        m = np.array([antenna.BSIG.get(int(s)) == b for s in r["sig"]])
        if not m.any():
            continue
        c = antenna.get(r["phone"], b, drive)
        if c is None:
            continue
        F[:, m] = antenna.phi(np.nan_to_num(B[:, m])) @ c
        has[m] = True
    if r["phone"] in HALF:
        F[:, np.isin(r["sig"], GALS)] *= -1
    return F, has
