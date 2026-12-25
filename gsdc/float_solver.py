"""First solution, satellites only: the whole trip at once with code, Doppler and phase changes.

It is the starting point of fusion.py, which adds the motion sensors.
"""

import os

import numpy as np

from . import config
from .common import C, OMGE, Renu, ecef2llh
from .observations import dense, georange

# Phones that give the carrier phase with the opposite sign
NEG = "sm-a205u", "sm-a217m", "sm-a505g", "sm-a600t", "sm-a505u"

# Phones whose GLONASS phase is useless
NOGLO = NEG + ("sm-s908b", "samsungs22ultra")

# Group of each signal: 0 GPS L1, 1 Galileo E1, 2 GLONASS, 3 BeiDou B1, 4 GPS L5, 5 E5a, 6 B2a
GRP = {0: 0, 7: 0, 3: 1, 2: 2, 5: 3, 1: 4, 8: 4, 4: 5, 6: 6}


def btd_solve(A, B, g):
    """Solves a symmetric block tridiagonal system by cyclic reduction. A, B: its blocks."""
    K = len(A)
    if K == 1:
        return np.linalg.solve(A, g[..., None])[..., 0]
    Ai = np.linalg.inv(A[1::2])
    L = B[0::2].transpose(0, 2, 1)
    R = B[1::2]
    nr = len(R)
    go = g[1::2][..., None]
    AiL = Ai @ L
    AiR = Ai[:nr] @ R
    Aig = Ai @ go
    Ae = A[0::2].copy()
    ge = g[0::2][..., None].copy()
    m = len(L)
    Ae[:m] -= B[0::2] @ AiL
    ge[:m] -= B[0::2] @ Aig
    Rt = R.transpose(0, 2, 1)
    Ae[1:1 + nr] -= Rt @ AiR
    ge[1:1 + nr] -= Rt @ Aig[:nr]
    Be = -(B[0::2][:nr] @ AiR)
    xe = btd_solve(Ae, Be, ge[..., 0])
    x = np.empty_like(g)
    x[0::2] = xe
    xo = Aig[..., 0] - (AiL @ xe[:m][..., None])[..., 0]
    xo[:nr] -= (AiR @ xe[1:1 + nr][..., None])[..., 0]
    x[1::2] = xo
    return x


def sigma_code(r):
    """Expected noise (m) of the distances by signal, strength and elevation."""
    cn = np.clip(np.nan_to_num(r["cn"], nan=15.0), 12, 50)
    sg = r["sig"][None]
    a = 1.2 + 2.9 * 10 ** (-(cn - 34) / 20)
    a = np.where(np.isin(sg, (1, 4, 6, 8)), 1.8 + 1.4 * 10 ** (-(cn - 30) / 20), a)
    a = np.where(sg == 2, 3.0 + 5.0 * 10 ** (-(cn - 34) / 20), a)
    el = np.clip(np.nan_to_num(r["el"], nan=5.0), 3, 90)
    return a * np.sqrt(1 + (0.35 / np.sin(np.radians(el))) ** 2)


def merge_base(c, r):
    """Average of the base stations with their clocks aligned. The nearest ones count more."""
    bP = c["bP"].astype(float)
    n, K, S = bP.shape
    sg = r["sig"]
    km = c["km"]
    if n == 0:
        return np.full((K, S), np.nan)
    L1 = sg == 0
    acc = np.zeros((K, S))
    w = np.zeros((K, S))
    ref = None
    for i in np.argsort(km):
        b = bP[i].copy()
        has = np.isfinite(b)
        if not has[:, L1].any():
            continue
        if ref is None:
            ref = b.copy()
            refg = {int(g): np.isfinite(b[:, sg == g]).any() for g in np.unique(sg)}
        else:
            d = np.nanmedian((ref - b)[:, L1], 1)
            q = np.isfinite(d)
            if not q.any():
                continue
            b = b + np.interp(np.arange(K), np.flatnonzero(q), d[q])[:, None]
            for g in np.unique(sg):
                m = sg == g
                e = np.nanmedian((ref - b)[:, m]) if m.any() else np.nan
                if np.isfinite(e):
                    b[:, m] += e
                elif refg.get(int(g)):
                    b[:, m] = np.nan
            new = ~np.isfinite(ref)
            ref[new] = b[new]
        wi = 1 / (km[i] + 8.0) ** 2 * np.isfinite(b)
        acc += np.nan_to_num(b) * wi
        w += wi
    return np.where(w > 0, acc / np.maximum(w, 1e-12), np.nan)


def prepare(name):
    """Observations of a trip with the base station corrections applied."""
    r = dense(name)
    ph = name.split("__")[2]
    r["phone"] = ph
    sg = -1.0 if ph in NEG else 1.0
    st = r["st"]
    with np.load(os.path.join(config.WORK, "corrections", name + ".npz")) as z:
        c = {k: z[k] for k in z.files}

    # Signals without base station data keep the corrections that come with the dataset
    P0 = r["P"] + r["sb"] - r["ion"] - r["tro"] - r["isrb"]
    r["c"] = c
    r["sp"] = c["sp"]
    r["el"] = c["el"].astype(float)
    b = merge_base(c, r)
    P1 = r["P"] + c["dts"] - c["trop"] - b
    hasg = np.zeros(r["S"], bool)
    for g in np.unique(r["sig"]):
        hasg[r["sig"] == g] = np.isfinite(b[:, r["sig"] == g]).any()
    r["corr"] = np.isfinite(P1) & hasg[None]
    r["Pc"] = np.where(hasg[None], P1, P0)
    r["Pc"][:, np.isin(r["sig"], (7, 8)) & ~hasg] = np.nan
    r["Lc"] = sg * r["L"] + c["dts"] - c["trop"]
    q = np.isfinite(r["ion"])
    if q.mean() > 0.99 * np.isfinite(r["L"]).mean():
        r["Lc"] = r["Lc"] + np.where(q, r["ion"], 0)
    r["Dc"] = r["Dr"] + r["sd"]
    r["Lok"] = ((st & 1) == 1) & np.isfinite(r["Lc"])
    r["slip"] = (st & 6) != 0
    if ph in NOGLO:
        r["Lok"][:, r["sig"] == 2] = False
    s = sigma_code(r)
    r["sP"] = np.where(r["corr"], s, np.hypot(s, 2.5))
    return r


def init_isb(r, p, okP, grp, ng):
    """Initial offset of each group of signals with respect to GPS L1."""
    rho = georange(r["sp"], p)[0]
    e = np.where(okP, r["Pc"] - rho, np.nan)
    m = grp == 0
    c = np.nanmedian(e[:, m], 1) if m.any() else np.full(len(e), np.nan)
    c[np.isfinite(e[:, m]).sum(1) < 3] = np.nan
    out = np.zeros(ng)
    if np.isfinite(c).sum() < 20:
        return out
    d = e - c[:, None]
    for g in range(1, ng):
        q = d[:, grp == g]
        if np.isfinite(q).sum() > 20:
            out[g] = np.nanmedian(q)
    return out


def solve(r, x0=None, iters=14, opt=None, v0=None, warm=False):
    """Position and velocity (ECEF) of every second, with Gauss-Newton on the whole trip."""
    # Limits and noise of code (P), phase changes (L), Doppler (D), motion (M) and acceleration (A)
    o = dict(
        elmin=10.0, cnmin=18.0, kP=1.5, sL=0.012, kL=2.0, sD=0.15, kD=2.0, sM=0.05,
        sA=(2.0, 2.0, 0.5), tail=4.0, Lc=0.0, v0=0.2,
    )
    if opt:
        o.update(opt)
    K, S = r["K"], r["S"]
    t = r["t"]
    dt = np.maximum(np.diff(t), 1e-3)
    grp = np.array([GRP[s] for s in r["sig"]])
    ng = 7
    if x0 is None:
        w = r["wls"].copy()
        ok = np.isfinite(w[:, 0]) & (np.abs(np.linalg.norm(w, axis=1) - 6.371e6) < 2e4)
        m = np.median(w[ok], 0)
        ok &= np.linalg.norm(w - m, axis=1) < 1e5
        x0 = np.stack([np.interp(t, t[ok], w[ok, i]) for i in range(3)], -1)
        q = np.stack([x0[np.clip(np.arange(K) + j, 0, K - 1)] for j in range(-4, 5)])
        x0 = np.median(q, 0)
    p = x0.copy()
    v = (
        v0.copy()
        if v0 is not None
        else np.clip(np.gradient(p, t, axis=0) if K > 2 else np.zeros_like(p), -45, 45)
    )
    ws = 5 if warm else 0
    la, lo, _ = ecef2llh(np.median(p, 0))
    Re = Renu(la, lo)
    n = 6 + ng
    base = np.isfinite(r["sp"][..., 0]) & (r["el"] > o["elmin"])
    okP = base & np.isfinite(r["Pc"]) & (r["cn"] > o["cnmin"]) & ((r["state"] & 1) == 1)
    okD = base & np.isfinite(r["Dc"]) & (r["cn"] > o["cnmin"])
    okL = base & r["Lok"]
    okT = okL[1:] & okL[:-1] & (np.abs(dt - 1) < 1.6)[:, None]
    sl = r["slip"][1:]
    isb = np.zeros((K, ng)) + init_isb(r, p, okP, grp, ng)[None]
    sP2 = 1 / r["sP"] ** 2
    Lc = r["Lc"]
    wm = lambda w, x: (w * np.nan_to_num(x)).sum(1) / np.maximum(w.sum(1), 1e-12)
    for it in range(iters):
        rho, u = georange(r["sp"], p)
        un = np.nan_to_num(u)
        A = np.zeros((K, n, n))
        B = np.zeros((K - 1, n, n))
        g = np.zeros((K, n))

        # Reflections change slowly when the car is slow, so the code counts less
        fc = 1 / (1 + o["Lc"] / np.maximum(np.linalg.norm(v, axis=1), o["v0"]))[:, None]

        # Code, with a free receiver clock in every second
        e = np.where(okP, r["Pc"] - rho - isb[:, grp], np.nan)
        if it == 0:
            c = np.nanmedian(np.where(np.isin(grp, (0, 1))[None], e, np.nan), 1)
            c = np.where(np.isfinite(c), c, np.nan_to_num(np.nanmedian(e, 1)))
        for _ in range(4 if it == 0 else 2):
            z = (e - c[:, None]) / r["sP"]
            W = np.where(
                okP, sP2 * fc / (1 + (z / (o["tail"] if it + ws < 3 else o["kP"])) ** 2), 0.0
            )
            W = np.nan_to_num(W)
            c = wm(W, e)
        f = np.nan_to_num(e - c[:, None])
        J = np.zeros((K, S, n))
        J[..., :3] = -un
        J[:, np.arange(S), 6 + grp] = 1.0
        JW = J * W[..., None]
        s1 = JW.sum(1)
        sw = np.maximum(W.sum(1), 1e-12)
        A += JW.transpose(0, 2, 1) @ J - s1[:, :, None] * s1[:, None, :] / sw[:, None, None]
        g += (f[:, None] @ JW)[:, 0]

        # Doppler
        sag = OMGE / C * (r["sv"][..., 0] * p[:, None, 1] - r["sv"][..., 1] * p[:, None, 0])
        eD = np.where(
            okD, r["Dc"] - (np.einsum("ksi,ksi->ks", r["sv"] - v[:, None], u) + sag), np.nan
        )
        cd = np.nan_to_num(np.nanmedian(eD, 1)) if it == 0 else cd
        sDk = (
            o["sD"]
            * np.sqrt(1 + (20 / np.maximum(np.nan_to_num(r["cn"], nan=15), 12)) ** 4 * 0.5)
        )
        for _ in range(3):
            WD = np.nan_to_num(
                np.where(okD, 1 / sDk**2 / (1 + ((eD - cd[:, None]) / sDk / o["kD"]) ** 2), 0)
            )
            cd = wm(WD, eD)
        fD = np.nan_to_num(eD - cd[:, None])
        JD = -un
        JWD = JD * WD[..., None]
        s1 = JWD.sum(1)
        sw = np.maximum(WD.sum(1), 1e-12)
        A[:, 3:6, 3:6] += (
            JWD.transpose(0, 2, 1) @ JD
            - s1[:, :, None] * s1[:, None, :] / sw[:, None, None]
        )
        g[:, 3:6] += (fD[:, None] @ JWD)[:, 0]

        # Phase change between consecutive seconds, also with a free clock
        eT = np.where(okT, np.diff(Lc - rho, axis=0), np.nan)
        if it == 0:
            ct = np.nan_to_num(np.nanmedian(eT, 1))
        sT = o["sL"] * np.where(sl, 3.0, 1.0)
        kk = [200.0, 60.0, 20.0, 8.0, 4.0][it + ws] if it + ws < 5 else o["kL"]
        for _ in range(3):
            WT = np.nan_to_num(
                np.where(okT, 1 / sT**2 / (1 + ((eT - ct[:, None]) / sT / kk) ** 2), 0)
            )
            ct = wm(WT, eT)
        fT = np.nan_to_num(eT - ct[:, None])
        u0, u1 = un[:-1], un[1:]
        W0 = u0 * WT[..., None]
        W1 = u1 * WT[..., None]
        a0, a1 = W0.sum(1), W1.sum(1)
        sw = np.maximum(WT.sum(1), 1e-12)[:, None, None]
        A[:-1, :3, :3] += W0.transpose(0, 2, 1) @ u0 - a0[:, :, None] * a0[:, None] / sw
        A[1:, :3, :3] += W1.transpose(0, 2, 1) @ u1 - a1[:, :, None] * a1[:, None] / sw
        B[:, :3, :3] -= W0.transpose(0, 2, 1) @ u1 - a0[:, :, None] * a1[:, None] / sw
        g[:-1, :3] += (fT[:, None] @ W0)[:, 0]
        g[1:, :3] -= (fT[:, None] @ W1)[:, 0]

        # Motion: the change of position has to match the velocity
        I = np.eye(3)
        w = 1 / (o["sM"] * np.maximum(dt, 1.0)) ** 2
        d = p[1:] - p[:-1] - (v[1:] + v[:-1]) * dt[:, None] / 2
        w = (
            w / (1 + (np.linalg.norm(d, axis=1) / (3 * o["sM"] * np.maximum(dt, 1))) ** 2)
            if it + ws > 3
            else w * 0.01
        )
        hd = dt / 2
        Jm0 = np.zeros((K - 1, 3, n))
        Jm1 = np.zeros((K - 1, 3, n))
        Jm0[:, :, :3] = -I
        Jm1[:, :, :3] = I
        Jm0[:, :, 3:6] = -hd[:, None, None] * I
        Jm1[:, :, 3:6] = -hd[:, None, None] * I

        def add(J0, J1, Wm, dd):
            WJ0 = Wm @ J0
            WJ1 = Wm @ J1
            A[:-1] += J0.transpose(0, 2, 1) @ WJ0
            A[1:] += J1.transpose(0, 2, 1) @ WJ1
            B[:] += J0.transpose(0, 2, 1) @ WJ1
            g[:-1] -= np.einsum("kji,kj->ki", WJ0, dd)
            g[1:] -= np.einsum("kji,kj->ki", WJ1, dd)

        add(Jm0, Jm1, w[:, None, None] * I, d)

        # Acceleration
        sa = np.array(o["sA"])
        Wa = Re.T @ np.diag(1 / sa**2) @ Re
        dv = v[1:] - v[:-1]
        qa = np.einsum("ki,ij,kj->k", dv, Wa, dv) / dt**2
        ra = 1 / (1 + qa / 9)
        Ja0 = np.zeros((K - 1, 3, n))
        Ja1 = np.zeros((K - 1, 3, n))
        Ja0[:, :, 3:6] = -I
        Ja1[:, :, 3:6] = I
        add(Ja0, Ja1, (ra / dt**2)[:, None, None] * Wa, dv)

        # Offsets between signals, almost constant
        Js0 = np.zeros((K - 1, ng, n))
        Js1 = np.zeros((K - 1, ng, n))
        Js0[:, :, 6:] = -np.eye(ng)
        Js1[:, :, 6:] = np.eye(ng)
        add(Js0, Js1, np.broadcast_to(np.eye(ng) / 0.02**2, (K - 1, ng, ng)), isb[1:] - isb[:-1])
        A[:, np.arange(6, n), np.arange(6, n)] += 1e-4 / K * 100
        g[:, 6:] -= isb * 1e-4 / K * 100
        A[:, 6, 6] += 1e4
        g[:, 6] -= 1e4 * isb[:, 0]
        A[:, np.arange(6), np.arange(6)] += 1e-9
        dx = btd_solve(A, B, g)
        stp = np.linalg.norm(dx[:, :3], axis=1)
        p = p + dx[:, :3]
        v = v + dx[:, 3:6]
        isb = isb + dx[:, 6:]
        if it + ws > 7 and np.quantile(stp, 0.99) < 3e-3:
            break
    return p, v
