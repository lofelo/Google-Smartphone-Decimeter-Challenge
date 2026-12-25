"""Step 4: the typical distance error of each phone model, learned from the training trips.

It depends on the direction the signal comes from (in car axes) and on its strength. A trip is never
corrected with what was learned from the trip itself.
"""

import glob
import os
import pickle

import numpy as np

from . import config
from .common import C, Renu, ecef2llh, trips
from .float_solver import GRP, init_isb, prepare
from .observations import car_axes, closest, georange, to_car

# Trip left out of the fit
BADC = ("2022-01-11-18-48-us-ca-mtv-n__pixel6pro",)

# Band of each signal: 0 L1/E1/B1, 1 L5/E5a/B2a, 2 GLONASS
BAND = np.array([0, 1, 2, 0, 1, 0, 1, 0, 1])
NB = 3

# Knots for signal strength, elevation and speed, number of coefficients and ridge of the fit
KN = np.array([20.0, 25, 30, 35, 40, 45])
KE = np.array([10.0, 20, 35, 55, 80])
KV = np.array([0.0, 1.5, 5, 12, 25])
NM = 15 + 5 + 3
NS = 1 + 15 + 5 + 4 + 4
RID = np.concatenate([np.full(15, 40.0), np.full(5, 5.0), np.full(3, 40.0)])
C0 = 1 / 0.6745

# Similar phone models, used together
FAM = {
    "pixel5a": ("pixel5a", "pixel5"),
    "pixel7": ("pixel7", "pixel7pro"),
    "xiaomimi8": ("mi8",),
    "samsunga32": ("samsunga325g", "sm-a325f", "sm-a226b"),
    "samsunga325g": ("samsunga325g", "sm-a325f", "sm-a226b"),
    "sm-a325f": ("sm-a325f", "samsunga325g", "sm-a226b"),
    "sm-a226b": ("sm-a226b", "sm-a325f", "samsunga325g"),
    "sm-a205u": ("sm-a205u", "sm-a217m", "sm-a505g", "sm-a600t"),
    "sm-a505u": ("sm-a505g", "sm-a205u", "sm-a217m", "sm-a600t"),
    "sm-a505g": ("sm-a505g", "sm-a205u", "sm-a217m", "sm-a600t"),
    "sm-a217m": ("sm-a217m", "sm-a205u", "sm-a505g", "sm-a600t"),
    "sm-a600t": ("sm-a600t", "sm-a205u", "sm-a217m", "sm-a505g"),
}


def residuals(r):
    """Error (m) of every distance at the true position, and satellite directions in car axes."""
    gt = r["gt"]
    ok = np.isfinite(gt[:, 0])
    x = np.stack([np.interp(r["t"], r["t"][ok], gt[ok, i]) for i in range(3)], -1)
    v = np.gradient(x, r["t"], axis=0)
    g = np.array([GRP[s] for s in r["sig"]])
    sP = r["sP"]
    tu = r["utc"] / 1e3 + 18 - 315964800
    good = (
        np.isfinite(r["Pc"])
        & r["corr"]
        & ((r["state"] & 1) == 1)
        & (r["el"] > 8)
        & (r["cn"] > 15)
        & ok[:, None]
    )
    isb = init_isb(r, x, good, g, 7)
    dt = np.zeros(r["K"])
    for _ in range(4):
        rho, u = georange(r["sp"], x + v * dt[:, None])
        e = np.where(good, r["Pc"] - rho - isb[g][None], np.nan)
        ck = np.nanmedian(e, 1)
        for _ in range(6):
            z = (e - ck[:, None]) / sP
            W = np.nan_to_num(1 / sP**2 / (1 + (z / 1.5) ** 2))
            ck = (W * np.nan_to_num(e)).sum(1) / np.maximum(W.sum(1), 1e-12)
        res = e - ck[:, None]
        for q in range(1, 7):
            m = g == q
            if m.any() and np.isfinite(res[:, m]).sum() > 50:
                y = res[:, m]
                w = np.nan_to_num(1 / sP[:, m] ** 2)
                b = np.nanmedian(y)
                for _ in range(5):
                    ww = w / (1 + (np.nan_to_num(y - b) / sP[:, m] / 1.5) ** 2) * np.isfinite(y)
                    b = (ww * np.nan_to_num(y)).sum() / ww.sum()
                isb[q] += b
        dt = (
            np.clip(
                np.nan_to_num(r["gps"] / 1e9 - r["toff"] - np.nan_to_num(ck) / C - tu), -0.05, 0.05
            )
            * (r["gps"] > 0)
        )
    la, lo, _ = ecef2llh(x[ok][0])
    e = u @ Renu(la, lo).T
    bear = r["bear"][closest(np.isfinite(r["bear"]) & (r["speed"] > 2.0))]
    return res, to_car(e, np.radians(np.nan_to_num(bear)))


def save(name):
    """Stores the residuals of a training trip."""
    r = prepare(name)
    res, B = residuals(r)
    np.savez(
        os.path.join(config.WORK, "code", name + ".npz"),
        sig=r["sig"],
        speed=r["speed"],
        **{
            k: x.astype(np.float32)
            for k, x in dict(res=res, B=B, cn=r["cn"], el=r["el"], sP=r["sP"]).items()
        },
    )


def hats(x, k):
    """Weights of a piecewise linear function with knots k."""
    x = np.clip(x, k[0], k[-1])
    i = np.clip(np.searchsorted(k, x, side="right") - 1, 0, len(k) - 2)
    f = (x - k[i]) / (k[i + 1] - k[i])
    o = np.zeros(x.shape + (len(k),), np.float32)
    np.put_along_axis(o, i[..., None], (1 - f)[..., None].astype(np.float32), -1)
    np.put_along_axis(o, (i + 1)[..., None], f[..., None].astype(np.float32), -1)
    return o


def poly(U, L=3):
    """Polynomials of the direction U, up to degree L."""
    x, y, z = U[..., 0], U[..., 1], U[..., 2]
    f = (
        [x**a * y**b for a in range(L + 1) for b in range(L + 1 - a) if a + b > 0]
        + [z * x**a * y**b for a in range(L) for b in range(L - a)]
    )
    return np.stack(f, -1)


def feat_mu(U, cn):
    """Terms of the bias: direction, strength cn and their product."""
    c = (np.clip(cn, 18, 46) - 34) / 10
    return np.concatenate([poly(U), hats(cn, KN)[..., 1:], U * c[..., None]], -1)


def feat_sg(U, cn, el, v):
    """Terms of the spread: direction, strength, elevation and speed."""
    return np.concatenate(
        [
            np.ones(U.shape[:-1] + (1,)),
            poly(U),
            hats(cn, KN)[..., 1:],
            hats(el, KE)[..., 1:],
            hats(np.broadcast_to(v, cn.shape), KV)[..., 1:],
        ],
        -1,
    )


def read(f):
    """Residuals of a trip as flat lists."""
    with np.load(f) as z:
        d = {k: z[k] for k in z.files}
    b = BAND[d["sig"]]
    g = np.isfinite(d["res"]) & (d["cn"] > 17) & (d["el"] > 8)
    K = len(g)
    k, s = np.nonzero(g)
    v = np.nan_to_num(d["speed"])
    return dict(
        k=k, K=K, y=d["res"][k, s].astype(float), b=b[s], sig=d["sig"][s],
        U=d["B"][k, s].astype(float), cn=d["cn"][k, s].astype(float),
        el=d["el"][k, s].astype(float), v=v[k], s0=d["sP"][k, s].astype(float),
    )


def normal(f, mu, ls):
    """Equations that a trip adds to the fit, given the current bias (mu) and spread (ls) models."""
    d = read(f)
    Fm = feat_mu(d["U"], d["cn"])
    Fs = feat_sg(d["U"], d["cn"], d["el"], d["v"])
    y = d["y"]
    b = d["b"]
    m = np.einsum("ij,ij->i", Fm, mu[b]) if mu is not None else 0 * y
    sg = np.exp(np.einsum("ij,ij->i", Fs, ls[b])) if ls is not None else d["s0"]
    gi = np.unique(d["sig"], return_inverse=True)[1]
    ng = gi.max() + 1
    ck = np.zeros(d["K"])
    ib = np.zeros(ng)
    for _ in range(12):
        e = y - m - ck[d["k"]] - ib[gi]
        w = 1 / sg**2 / (1 + (e / sg) ** 2 / 3)
        ck += np.bincount(d["k"], w * e, d["K"]) / np.maximum(np.bincount(d["k"], w, d["K"]), 1e-9)
        e = y - m - ck[d["k"]] - ib[gi]
        w = 1 / sg**2 / (1 + (e / sg) ** 2 / 3)
        ib += np.bincount(gi, w * e, ng) / np.maximum(np.bincount(gi, w, ng), 1e-9)
        ib -= ib[0]

    # While the car is stopped the errors repeat, so they count less
    e = y - m - ck[d["k"]] - ib[gi]
    w = 1 / sg**2 / (1 + (e / sg) ** 2 / 3)
    w = w * np.minimum(1, 0.15 + d["v"] / 8)
    n = NB * NM + ng
    X = np.zeros((len(y), n))
    for q in range(NB):
        i = b == q
        X[i, q * NM:(q + 1) * NM] = Fm[i]
    X[np.arange(len(y)), NB * NM + gi] = 1
    yy = y - ck[d["k"]]
    sw = np.maximum(np.bincount(d["k"], w, d["K"]), 1e-9)
    o = np.argsort(d["k"], kind="stable")
    st = np.searchsorted(d["k"][o], np.arange(d["K"]))
    has = np.bincount(d["k"], minlength=d["K"]) > 0
    Xw = X * w[:, None]
    Sx = np.add.reduceat(Xw[o], np.minimum(st, len(o) - 1), 0) * has[:, None]
    Sy = np.bincount(d["k"], w * yy, d["K"])
    N = Xw.T @ X - (Sx / sw[:, None]).T @ Sx
    h = Xw.T @ yy - Sx.T @ (Sy / sw)
    A, B_, D_ = (
        N[:NB * NM, :NB * NM], N[:NB * NM, NB * NM:], N[NB * NM:, NB * NM:] + 1e-6 * np.eye(ng)
    )
    Di = np.linalg.solve(D_, np.concatenate([B_.T, h[NB * NM:, None]], 1))
    N1 = A - B_ @ Di[:, :-1]
    h1 = h[:NB * NM] - B_ @ Di[:, -1]

    # Spread: regression of the logarithm of the error
    L = np.log(np.abs(e) + 0.05)
    Ns = np.zeros((NB, NS, NS))
    hs = np.zeros((NB, NS))
    ws = np.minimum(1, 0.15 + d["v"] / 8)
    for q in range(NB):
        i = b == q
        a = Fs[i] * ws[i, None]
        Ns[q] = a.T @ Fs[i]
        hs[q] = a.T @ L[i]
    return (
        os.path.basename(f)[:-4],
        N1,
        h1,
        Ns,
        hs,
        np.array(
            [
                np.median(np.abs(e[b == q]) / sg[b == q]) if (b == q).any() else np.nan
                for q in range(NB)
            ]
        ),
    )


def solve_mu(N, h, prior=None, k=1.0):
    """Coefficients of the bias, pulled towards the prior."""
    R = np.diag(np.tile(RID, NB) * k)
    p = np.zeros(NB * NM) if prior is None else prior.ravel()
    return np.linalg.solve(N + R, h + R @ p).reshape(NB, NM)


def solve_ls(Ns, hs, prior=None, k=30.0):
    """Coefficients of the logarithm of the spread, pulled towards the prior."""
    R = np.eye(NS) * k
    R[0, 0] = 1e-3 if prior is None else k
    return np.stack(
        [
            np.linalg.solve(
                Ns[q] + R, hs[q] + R @ (prior[q] if prior is not None else np.zeros(NS))
            )
            for q in range(NB)
        ]
    )


def combine(R, phone, exclude=None):
    """Model of a phone: a general one, refined with the trips of that phone."""
    T = [r for r in R if r[0].split("__")[1] != exclude]
    Ng = sum(r[1] for r in T)
    hg = sum(r[2] for r in T)
    Sg = sum(r[3] for r in T)
    tg = sum(r[4] for r in T)
    mu0 = solve_mu(Ng, hg)
    ls0 = solve_ls(Sg, tg)
    fam = FAM.get(phone, (phone,))
    P = [r for r in T if r[0].split("__")[2] in fam]
    if not P:
        return mu0, ls0
    return (
        solve_mu(sum(r[1] for r in P), sum(r[2] for r in P), mu0, 4.0),
        solve_ls(sum(r[3] for r in P), sum(r[4] for r in P), ls0, 200.0),
    )


_model = None


def get(phone, drive):
    """Model of a phone learned from every drive but this one."""
    global _model
    if _model is None:
        with open(os.path.join(config.WORK, "code.pkl"), "rb") as f:
            _model = pickle.load(f)
    mu, ls = combine(_model["sums"], phone, drive)
    return mu, ls, _model["scale"]


def apply(phone, exclude, sig, U, cn, el, v):
    """Bias and spread (m) of every observation."""
    mu, ls, sc = get(phone, exclude)
    b = BAND[sig]
    cn = np.clip(np.nan_to_num(cn, nan=18.0), 15, 50)
    el = np.nan_to_num(el, nan=5.0)
    U = np.nan_to_num(U)
    Fm = feat_mu(U, cn)
    Fs = feat_sg(U, cn, el, np.nan_to_num(v)[:, None])
    return (
        np.einsum("ksj,sj->ks", Fm, mu[b]),
        np.exp(np.clip(np.einsum("ksj,sj->ks", Fs, ls[b]), -2.5, 4)) * sc[b][None],
    )


def remove(r, p, v):
    """Observations without the typical error of the phone, near an approximate trajectory."""
    q = dict(r)
    B, sp = car_axes(r, p, v)
    m, s = apply(r["phone"], r["name"].split("__")[1], r["sig"], B, r["cn"], r["el"], sp)
    q["Pc"] = r["Pc"] - m
    q["sP"] = np.where(r["corr"], s, np.hypot(s, 2.5))
    return q


def _normal(job):
    return normal(*job)


def run():
    """Fits bias and spread together, in four rounds."""
    config.folder("code")
    config.parallel(save, trips("train"))
    F = [
        f
        for f in sorted(glob.glob(os.path.join(config.WORK, "code", "*.npz")))
        if not any(b in f for b in BADC)
    ]
    phone = [os.path.basename(f)[:-4].split("__")[2] for f in F]
    M = {p: (None, None) for p in phone}
    sc = np.full(NB, C0)
    for it in range(4):
        R = config.parallel(_normal, [(f, *M[p]) for f, p in zip(F, phone)])
        for p in sorted(M):
            mu, ls = combine(R, p)
            M[p] = mu, ls + np.log(sc)[:, None] * np.eye(1, NS)[0]
        if it > 0:
            sc = sc * np.nanmedian(np.stack([r[-1] for r in R]), 0) / 0.6745
    with open(os.path.join(config.WORK, "code.pkl"), "wb") as f:
        pickle.dump(dict(sums=R, scale=sc), f)
