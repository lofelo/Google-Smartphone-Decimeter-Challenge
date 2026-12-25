"""The carrier wave as a fine ruler: finds the position where the waves of all the satellites fit.

The wave repeats every 19-25 cm, so many positions fit equally well for a single satellite. For each
8-second window the likelihood is computed on a 3D grid around the trajectory of fusion.py, and a
forward-backward filter links the windows.
"""

import numba as nb
import numpy as np

from . import phase
from .common import Renu, ecef2llh
from .observations import georange, heading, to_car, wavelengths

OPT = dict(
    T=8.0,  # length of a window (s)
    rng=(1.5, 1.5, 2.0),  # half size of the grid: east, north and up (m)
    res=(0.04, 0.04, 0.06),  # step of the grid (m)
    tc=27.0,  # seconds between independent samples when the car moves
    ts=150.0,  # and when it is stopped
    qh=0.012,  # drift of the trajectory in a second: horizontal (m)
    qv=0.016,  # and vertical (m)
    eps=0.03,  # chance of a jump between two windows
    big=0.10,  # and its size (m)
    uni=1e-6,  # chance of a jump to any other cell
    sph=0.45,  # width of the prior around the trajectory: horizontal (m)
    spv=0.9,  # and vertical (m)
    tp=120.0,  # seconds in which that prior counts once
    elmin=10.0,  # lowest elevation of the satellites (degrees)
    cnmin=22.0,  # lowest signal strength (dB-Hz)
    dphi=0.045,  # step of the integral over the clock (cycles)
    rmax=0.90,  # highest coherence
)

# Logistic model of the phase quality fitted to the training trips: knots for signal strength and
# elevation, weights, and terms of each phone for L1 and L5
KC = np.array([22.0, 28, 34, 40, 46])
KL = np.array([10.0, 20, 35, 55, 80])
WR = np.array(
    [
        -2.11, -1.34, -0.77, -0.31, 0.25, 0.91, 1.44, 1.36, 1.10, 1.42, 1.07, 0.36, -0.23, 0.21,
        0.29, -0.19,
    ]
)
RHO0 = {
    "mi8": (-0.31, -0.32), "pixel4": (-0.26, 0.06), "pixel4xl": (-0.16, -0.10),
    "pixel5": (-0.32, -0.02), "pixel5a": (-0.39, 0.0), "pixel6pro": (-0.63, 0.23),
    "pixel7": (-0.56, -0.46), "pixel7pro": (-0.26, -0.28), "sm-g988b": (-0.71, 0.21),
    "sm-s908b": (-0.49, 0.48), "xiaomimi8": (-0.31, -0.32),
}


@nb.njit(fastmath=True, cache=True)
def band_like(ar, ai, kx, ky, kz, rh, c0, c1, gx, gy, gz, z0, z1, dphi, out):
    """Adds to out the log likelihood of a band in every cell, for any clock."""
    S = len(ar)
    nz = len(gz)
    tp = 2 * np.pi
    Ur = np.empty((nz, S), np.float32)
    Ui = np.empty((nz, S), np.float32)
    wr = np.empty(S, np.float32)
    wi = np.empty(S, np.float32)
    zr = np.empty(S, np.float32)
    zi = np.empty(S, np.float32)
    P = np.empty(8, np.float32)
    C = np.empty(8, np.float32)
    Z = np.empty(8, np.float32)
    c0f = c0.astype(np.float32)
    c1f = c1.astype(np.float32)
    r1 = rh.astype(np.float32)
    cp = np.empty(8, np.float32)
    sp = np.empty(8, np.float32)
    for f in range(8):
        cp[f] = np.cos(tp * (f - 3.5) * dphi)
        sp[f] = np.sin(tp * (f - 3.5) * dphi)
    ld = np.float32(np.log(dphi))
    for s in range(S):
        for z in range(nz):
            Ur[z, s] = np.cos(tp * kz[s] * gz[z])
            Ui[z, s] = np.sin(tp * kz[s] * gz[z])
    for x in range(len(gx)):
        for y in range(len(gy)):
            if z1[x, y] <= z0[x, y]:
                continue
            for s in range(S):
                a = tp * (kx[s] * gx[x] + ky[s] * gy[y])
                c = np.cos(a)
                d = np.sin(a)
                wr[s] = ar[s] * c - ai[s] * d
                wi[s] = ar[s] * d + ai[s] * c
            for z in range(z0[x, y], z1[x, y]):
                m = np.float32(0.0)
                n = np.float32(0.0)
                for s in range(S):
                    r = wr[s] * Ur[z, s] - wi[s] * Ui[z, s]
                    i = wr[s] * Ui[z, s] + wi[s] * Ur[z, s]
                    zr[s] = r
                    zi[s] = i
                    m += r1[s] * r
                    n += r1[s] * i
                q = np.float32(1.0) / np.sqrt(m * m + n * n + np.float32(1e-12))
                m *= q
                n *= q
                for f in range(8):
                    P[f] = 1.0
                    C[f] = m * cp[f] - n * sp[f]
                    Z[f] = n * cp[f] + m * sp[f]
                for s in range(S):
                    a0 = c0f[s]
                    r = c1f[s] * zr[s]
                    i = c1f[s] * zi[s]
                    for f in range(8):
                        P[f] *= a0 - r * C[f] - i * Z[f]
                t = np.float32(0.0)
                for f in range(8):
                    t += np.float32(1.0) / P[f]
                out[x, y, z] += np.log(t) + ld


@nb.njit(fastmath=True, cache=True)
def conv1(a, k, ax, o):
    """Convolution along an axis with the symmetric kernel k[0..r]."""
    n0, n1, n2 = a.shape
    r = len(k) - 1
    if ax == 2:
        for i in range(n0):
            for j in range(n1):
                for l in range(n2):
                    t = a[i, j, l] * k[0]
                    for q in range(1, r + 1):
                        if l - q >= 0:
                            t += k[q] * a[i, j, l - q]
                        if l + q < n2:
                            t += k[q] * a[i, j, l + q]
                    o[i, j, l] = t
    elif ax == 1:
        for i in range(n0):
            for j in range(n1):
                for l in range(n2):
                    o[i, j, l] = a[i, j, l] * k[0]
                for q in range(1, r + 1):
                    if j - q >= 0:
                        for l in range(n2):
                            o[i, j, l] += k[q] * a[i, j - q, l]
                    if j + q < n1:
                        for l in range(n2):
                            o[i, j, l] += k[q] * a[i, j + q, l]
    else:
        for i in range(n0):
            for j in range(n1):
                for l in range(n2):
                    o[i, j, l] = a[i, j, l] * k[0]
                for q in range(1, r + 1):
                    if i - q >= 0:
                        for l in range(n2):
                            o[i, j, l] += k[q] * a[i - q, j, l]
                    if i + q < n0:
                        for l in range(n2):
                            o[i, j, l] += k[q] * a[i + q, j, l]


def kern(s):
    """Half of a Gaussian kernel of width s (cells)."""
    r = max(1, int(np.ceil(2.6 * s)))
    k = np.exp(-0.5 * (np.arange(r + 1) / max(s, 0.15)) ** 2)
    return (k / (k[0] + 2 * k[1:].sum())).astype(np.float32)


def blur(a, sh, sv, t):
    """Gaussian blur: sh in the horizontal axes, sv in the vertical one."""
    b = np.empty_like(a)
    k = kern(sh)
    conv1(a, k, 0, b)
    conv1(b, k, 1, t)
    conv1(t, kern(sv), 2, b)
    return b


def hat(x, k):
    """Weights of a piecewise linear function with knots k."""
    x = np.clip(x, k[0], k[-1])
    i = np.clip(np.searchsorted(k, x, side="right") - 1, 0, len(k) - 2)
    f = (x - k[i]) / (k[i + 1] - k[i])
    o = np.zeros(x.shape + (len(k),))
    np.put_along_axis(o, i[..., None], (1 - f)[..., None], -1)
    np.put_along_axis(o, (i + 1)[..., None], f[..., None], -1)
    return o


def rho_model(phone, bn, gal, cn, el, amp, con, n, sp):
    """Expected coherence (0-1) of the phase of each satellite in a window."""
    X = np.concatenate(
        [
            hat(cn, KC),
            hat(el, KL)[:, 1:],
            np.log(np.clip(amp, 0.2, 2))[:, None],
            np.log(np.clip(con, 0.1, 1))[:, None],
            np.log(np.clip(n, 0.1, 1))[:, None],
            np.full((len(cn), 1), float(sp < 0.5)),
            (gal & (bn == 0))[:, None] * 1.0,
            (gal & (bn == 1))[:, None] * 1.0,
            (bn == 1)[:, None] * 1.0,
        ],
        1,
    )
    return (
        0.02
        + 0.93 / (1 + np.exp(-np.clip(X @ WR + np.array(RHO0.get(phone, (-0.4, 0.0)))[bn], -4, 4)))
    )


def windows(r, p, v, te):
    """Mean phase of every satellite in each window, relative to the trajectory p."""
    o = OPT
    y = phase.rover(r)
    lam = wavelengths(r["sig"])
    rho, u = georange(r["sp"], p)
    la, lo, _ = ecef2llh(np.median(p, 0))
    Re = Renu(la, lo)
    e = np.nan_to_num(u @ Re.T)
    h, sp = heading(v, Re)
    F, has = phase.pattern(r, to_car(e, h))
    ok = phase.valid(r, y, o["elmin"], o["cnmin"])
    bn = np.array([phase.BND.get(int(q), 9) for q in r["sig"]])
    ok &= has[None]
    Y = y - rho

    # Clock of the phase, followed from one second to the next; brk marks where it is lost
    d = np.where(ok[1:] & ok[:-1] & ~r["slip"][1:], np.diff(Y, axis=0), np.nan)
    m = np.nanmedian(d, 1)
    q1 = np.abs(d - m[:, None]) < 0.06
    dc = np.nanmean(np.where(q1, d, np.nan), 1)
    nt = np.where(np.isfinite(d), q1, False).sum(1)
    ck = np.concatenate([[0], np.cumsum(np.nan_to_num(dc))])
    brk = np.concatenate([[0], np.cumsum((nt < 3) | ~np.isfinite(dc))])
    iw = np.floor((te - te[0]) / o["T"]).astype(int)
    nw = iw[-1] + 1
    K = len(Y)
    z = np.exp(2j * np.pi * (np.nan_to_num(Y) - ck[:, None]) / lam - 1j * np.angle(F))
    amp = np.abs(F)
    W = []
    for w in range(nw):
        k = np.flatnonzero(iw == w)
        if len(k) == 0:
            W.append(None)
            continue

        # If the clock is lost inside the window, only the longest stretch is used
        ub, cn = np.unique(brk[k], return_counts=True)
        k2 = k[brk[k] == ub[np.argmax(cn)]]
        g = ok[k2]
        n = g.sum(0)
        s = np.flatnonzero(n > 0)
        a = (z[k2][:, s] * g[:, s]).sum(0)
        con = np.abs(a) / n[s]
        U = (e[k2][:, s] * g[:, s, None]).sum(0) / n[s, None]

        def mean(x):
            return (np.nan_to_num(x[k2][:, s]) * g[:, s]).sum(0) / n[s]

        rh = np.clip(
            rho_model(
                r["phone"], bn[s], np.isin(r["sig"][s], phase.GALS), mean(r["cn"]), mean(r["el"]),
                mean(amp), con, n[s] / len(k), sp[k].mean(),
            ),
            0.0,
            o["rmax"],
        )
        sk = sp[k]
        dt = o["T"] / max(len(k), 1)
        beta = (
            dt * np.where(sk > 2, 1 / o["tc"], np.where(sk > 0.3, 0.6 / o["tc"], 1 / o["ts"]))
        ).sum()
        few = nt[np.clip(k, 0, K - 2)]
        W.append(
            dict(
                s=s, a=a / np.maximum(np.abs(a), 1e-9), U=U, rho=rh, bn=bn[s], beta=beta,
                bad3=int((few < 3).sum()), bad5=int((few < 5).sum()),
            )
        )
    return W, dict(iw=iw, nw=nw, Re=Re, lam=lam)


def smooth(W, lam, prior=None):
    """Forward-backward filter. prior: function (window, gx, gy, gz) -> log density or None."""
    o = OPT
    g = [np.arange(-R, R + 1e-9, d) for R, d in zip(o["rng"], o["res"])]
    sh = tuple(len(x) for x in g)
    nw = len(W)

    # Only the cells inside an ellipsoid are used (z0 to z1 in each column)
    h2 = (g[0][:, None] ** 2 + g[1][None] ** 2) / (o["rng"][0] * 1.02) ** 2
    zm = o["rng"][2] * np.sqrt(np.clip(1.0 - h2, 0, 1))
    z0 = np.searchsorted(g[2], -zm - 1e-9)
    z1 = np.searchsorted(g[2], zm + 1e-9)
    z1[h2 > 1] = 0
    z0[h2 > 1] = 0
    iz = np.arange(sh[2])[None, None]
    M = (iz >= z0[..., None]) & (iz < z1[..., None])
    E = np.zeros((nw,) + sh, np.float16)
    lp = (
        -0.5
        * (
            (g[0][:, None, None] ** 2 + g[1][None, :, None] ** 2) / o["sph"] ** 2
            + g[2][None, None] ** 2 / o["spv"] ** 2
        ).astype(np.float32)
    )
    L = np.zeros(sh, np.float32)
    for w in range(nw):
        x = W[w]
        e = lp * (o["T"] / o["tp"])
        if x is not None:
            L[:] = 0
            for b in (0, 1):
                i = np.flatnonzero((x["bn"] == b) & (x["rho"] > 0.08))
                if len(i) < 4:
                    continue
                rh = x["rho"][i]
                c0 = (1 + rh**2) / (1 - rh**2)
                c1 = 2 * rh / (1 - rh**2)
                k = x["U"][i] / lam[x["s"][i]][:, None]
                band_like(
                    x["a"][i].real, x["a"][i].imag, k[:, 0], k[:, 1], k[:, 2], rh, c0, c1, g[0],
                    g[1], g[2], z0, z1, o["dphi"], L,
                )
            e = e + L * np.float32(min(x["beta"], 1.0))
        q = prior(w, *g) if prior is not None else None
        if q is not None:
            e = e + q
        E[w] = np.maximum(np.where(M, e - np.float64(e[M].max()), -6e4), -6e4)
    t = np.empty(sh, np.float32)
    A = np.empty((nw,) + sh, np.float16)
    f = np.ones(sh, np.float32)

    def step(f, x):
        T = o["T"]
        b3, b5 = (x["bad3"], x["bad5"]) if x is not None else (int(T), int(T))
        qh = np.sqrt(o["qh"] ** 2 * T + b5 * 0.03**2 + b3 * 0.10**2)
        qv = np.sqrt(o["qv"] ** 2 * T + b5 * 0.04**2 + b3 * 0.12**2)
        a = blur(f, qh / o["res"][0], qv / o["res"][2], t)
        c = blur(f, max(o["big"], qh) / o["res"][0], 1.3 * max(o["big"], qh) / o["res"][2], t)
        a = (1 - o["eps"]) * a + o["eps"] * c + o["uni"] * f.mean()
        return a / a.max()

    for w in range(nw):
        f = f * np.exp(E[w].astype(np.float32))
        f /= max(f.max(), 1e-30)
        A[w] = f
        f = step(f, W[w])

    # Backward pass. D: center of the most likely 13 cm circle, conf: its probability, mean: average
    # of all the cells; sd, sf: their spreads
    b = np.ones(sh, np.float32)
    D = np.zeros((nw, 3))
    conf = np.zeros(nw)
    Pm = np.zeros((nw, 3))
    sd = np.zeros((nw, 3))
    sf = np.zeros((nw, 3))
    gx, gy, gz = g
    R2 = 0.13**2
    rr = int(np.ceil(0.13 / o["res"][0]))
    jj = np.arange(-rr, rr + 1)
    ij = [(i, j) for i in jj for j in jj if (i * i + j * j) * o["res"][0] ** 2 <= R2]
    for w in range(nw - 1, -1, -1):
        G = A[w].astype(np.float32) * b
        s = float(G.sum()) + 1e-30
        H = G.sum(2) / s
        Mp = np.pad(H, rr)
        Q = sum(Mp[rr + i:rr + i + sh[0], rr + j:rr + j + sh[1]] for i, j in ij)
        i, j = np.unravel_index(np.argmax(Q), Q.shape)
        m = (gx[:, None] - gx[i]) ** 2 + (gy[None] - gy[j]) ** 2 <= R2
        HH = H * m
        c = HH.sum() + 1e-30
        conf[w] = c
        Gz = (G * m[..., None]).sum((0, 1))
        gs = Gz.sum() + 1e-30
        D[w] = (HH * gx[:, None]).sum() / c, (HH * gy[None]).sum() / c, (Gz * gz).sum() / gs
        Pm[w] = (H * gx[:, None]).sum(), (H * gy[None]).sum(), (G.sum((0, 1)) * gz).sum() / s
        sd[w] = (
            np.sqrt((HH * (gx[:, None] - D[w, 0]) ** 2).sum() / c),
            np.sqrt((HH * (gy[None] - D[w, 1]) ** 2).sum() / c),
            np.sqrt((Gz * (gz - D[w, 2]) ** 2).sum() / gs),
        )
        Hx, Hy, Hz = H.sum(1), H.sum(0), G.sum((0, 1)) / s
        sf[w] = (
            np.sqrt((Hx * (gx - Pm[w, 0]) ** 2).sum()),
            np.sqrt((Hy * (gy - Pm[w, 1]) ** 2).sum()),
            np.sqrt((Hz * (gz - Pm[w, 2]) ** 2).sum()),
        )
        if w:
            b = b * np.exp(E[w].astype(np.float32))
            b /= max(b.max(), 1e-30)
            b = step(b, W[w - 1])
    return dict(D=D, conf=conf, mean=Pm, sd=sd, sf=sf)


class FixPrior:
    """Positions found by the search, as a factor for fusion.solve, and their confidence."""

    def __init__(self, r, p, v, te, prior=None):
        W, I = windows(r, p, v, te)
        H = smooth(W, I["lam"], prior)
        iw, nw = I["iw"], I["nw"]
        T = np.array([max((iw == w).sum(), 1) for w in range(nw)])
        sure = (H["conf"] >= 0.8)[:, None]
        X = np.where(sure, H["D"], H["mean"])
        sg = (
            np.sqrt(np.where(sure, H["sd"], H["sf"]) ** 2 + np.array([0.04, 0.04, 0.07]) ** 2)
            * np.sqrt(T)[:, None]
        )
        tc = np.array(
            [
                te[iw == w].mean() if (iw == w).any() else te[0] + (w + 0.5) * OPT["T"]
                for w in range(nw)
            ]
        )
        self.x = p + np.stack([np.interp(te, tc, X[:, i]) for i in range(3)], -1) @ I["Re"]
        self.sg = sg[iw]
        self.T = T[iw]
        self.conf = H["conf"][iw]

    def __call__(self, p, v, it, Re, x0):
        d = (self.x - x0) @ Re.T - p
        q = ((d / self.sg * np.sqrt(self.T)[:, None]) ** 2).sum(1)
        w = 1 / (1 + q / 18.75) if it > 3 else np.ones(len(p))
        H = np.zeros((len(p), 3, 3))
        H[:, [0, 1, 2], [0, 1, 2]] = w[:, None] / self.sg**2
        return H, d
