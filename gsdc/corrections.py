"""Step 3: the error that the nearest base stations see in every satellite, second by second.

A base station does not move and its position is known, so whatever it measures wrong comes from the
satellites and the atmosphere. The phone sees almost the same error, and it can be subtracted.
"""

import os

import numpy as np

from . import config, download, rinex
from .common import C, OMGE, Renu, ecef2llh, trips
from .observations import FREQ, dense, georange

# RINEX 3 codes of distance and phase, by preference, and RINEX 2 codes of each signal
MAP = {
    0: (("C1C", "C1W", "C1X"), ("L1C", "L1X", "L1W"), "C1", "L1"),
    1: (("C5Q", "C5X", "C5I"), ("L5Q", "L5X", "L5I"), "C5", "L5"),
    2: (("C1C", "C1P"), ("L1C", "L1P"), "C1", "L1"),
    3: (("C1C", "C1X", "C1B"), ("L1C", "L1X", "L1B"), "C1", "L1"),
    4: (("C5Q", "C5X", "C5I"), ("L5Q", "L5X", "L5I"), "C5", "L5"),
    5: (("C2I", "C1I"), ("L2I", "L1I"), "C2", "L2"),
    6: (("C5P", "C5X", "C5D"), ("L5P", "L5X", "L5D"), "C5", "L5"),
    7: (("C1C", "C1X"), ("L1C", "L1X"), "C1", "L1"),
    8: (("C5Q", "C5X", "C5I"), ("L5Q", "L5X", "L5I"), "C5", "L5"),
}
SYSTEMS = {1: "G", 3: "R", 4: "J", 5: "C", 6: "E"}
KEEP = {
    "C1C", "C1W", "C1X", "C1B", "C1P", "C5Q", "C5X", "C5I", "C2I", "C1I", "C5P", "C5D", "L1C",
    "L1X", "L1W", "L1B", "L1P", "L5Q", "L5X", "L5I", "L2I", "L1I", "L5P", "L5D", "C1", "L1", "C5",
    "L5", "C2", "L2", "P1", "C2W",
}


def tropo(lat, h, el):
    """Delay (m) of the troposphere: Saastamoinen with a standard atmosphere."""
    h = np.clip(h + 30.0, -100, 5000)
    P = 1013.25 * (1 - 2.2557e-5 * h) ** 5.2568
    T = 15.0 - 6.5e-3 * h + 273.15
    e = 6.108 * 0.6 * np.exp((17.15 * T - 4684.0) / (T - 38.45))
    zh = 0.0022768 * P / (1 - 0.00266 * np.cos(2 * np.radians(lat)) - 0.00028 * h / 1e3)
    zw = 0.002277 * (1255.0 / T + 0.05) * e
    s = np.sin(np.radians(np.clip(el, 3, 90)))
    return (
        zh * 1.0012 / (s + 0.00143 / (np.tan(np.radians(np.clip(el, 3, 90))) + 0.0445))
        + zw * 1.0004 / (s + 0.00035 / (np.tan(np.radians(np.clip(el, 3, 90))) + 0.017))
    )


def geom(E, sat, ttx, x):
    """Distance, direction and clock (m) of a satellite. ttx: its time when it sent the signal."""
    P, d = rinex.satpos(E, sat, ttx)
    P, d = rinex.satpos(E, sat, ttx - np.nan_to_num(d))
    v = P - x
    r = np.linalg.norm(v, axis=-1)
    rho = r + OMGE * (P[:, 0] * x[..., 1] - P[:, 1] * x[..., 0]) / C
    u = v / r[:, None]
    return rho, u, d * C


def base_series(obs, E, pos, keys, glo=None):
    """Code and phase residuals (m) of a base station for every signal of the phone."""
    t = obs["t"] / 1e9
    la, lo, h = ecef2llh(pos)
    Re = Renu(la, lo)
    out = {}
    geo = {}
    TP = []
    for cons, svid, sig in keys:
        if sig not in MAP:
            continue
        cc, lc, c2, l2 = MAP[sig]
        sat = satname(cons, svid)
        cand = (cc, lc) if obs["ver"] >= 3 else ((c2,), (l2,))
        cP = next((obs["obs"][sat, c] for c in cand[0] if (sat, c) in obs["obs"]), None)
        cL = next((obs["obs"][sat, c] for c in cand[1] if (sat, c) in obs["obs"]), None)
        if cP is None:
            cP = next(
                (
                    obs["obs"][sat, c]
                    for c in (
                        "C1C", "C1W", "C2W", "C1", "P1", "C2I", "C1X", "C1P", "C5X", "C5Q"
                    )
                    if (sat, c) in obs["obs"]
                ),
                None,
            )
            hasP = False
        else:
            hasP = True
        if cP is None:
            continue
        if sat not in geo:
            rho, u, dt = geom(E, sat, t - np.nan_to_num(cP, nan=0.075 * C) / C, pos)
            el = np.degrees(np.arcsin(np.clip(u @ Re[2], -1, 1)))
            geo[sat] = rho, dt, tropo(la, h, el), el
        rho, dt, tr, el = geo[sat]
        ok = np.isfinite(rho) & (el > 5)
        fr = FREQ[sig]
        if sig == 2:
            k = (glo or {}).get(svid)
            if k is None:
                continue
            fr = 1602e6 + 0.5625e6 * k
        RP = np.where(ok, cP - rho + dt - tr, np.nan) if hasP else np.full(len(t), np.nan)
        RL = (
            np.where(ok, cL * C / fr - rho + dt - tr, np.nan)
            if cL is not None
            else np.full(len(t), np.nan)
        )
        out[cons, svid, sig] = [RP, RL, el]
        if sig == 0 and hasP:
            TP.append(np.where(el > 15, RP, np.nan))
    if not TP:
        return None
    clk = np.nanmedian(np.array(TP), 0)
    for k in out:
        out[k][0] = out[k][0] - clk
        out[k][1] = out[k][1] - clk
    return out


def interp_series(tb, y, t, maxgap=65.0):
    """Linear interpolation that does not cross gaps."""
    ok = np.isfinite(y)
    r = np.full(len(t), np.nan)
    if ok.sum() < 2:
        return r
    a, b = tb[ok], y[ok]
    j = np.clip(np.searchsorted(a, t, side="right"), 1, len(a) - 1)
    g = a[j] - a[j - 1]
    w = (t - a[j - 1]) / g
    good = (g <= maxgap) & (w > -0.05) & (w < 1.05)
    return np.where(good, b[j - 1] * (1 - w) + b[j] * w, np.nan)


def satname(cons, svid):
    """RINEX name of a satellite."""
    return f"{SYSTEMS[cons]}{(svid - 192 if cons == 4 and svid > 190 else svid):02d}"


def load_nav(days):
    """Orbits of all the satellites on the given days."""
    E = {}
    for d in days:
        for s, l in rinex.read_nav(download.orbit_file(d)).items():
            E.setdefault(s, []).extend(l)
    return E


def common_phase_clock(Y):
    """Clock (m) shared by all the satellites, from their median change between epochs."""
    d = np.diff(Y, axis=0)
    c = np.nan_to_num(np.nanmedian(d, 1))
    return np.concatenate([[0], np.cumsum(c)])


def smooth(t, y, half=75.0):
    """Moving average that leaves out the outliers. half: seconds on each side."""
    r = np.full(len(t), np.nan)
    for i in range(len(t)):
        m = (np.abs(t - t[i]) <= half) & np.isfinite(y)
        if m.sum() >= 2 or (m.sum() == 1 and np.isfinite(y[i])):
            v = y[m]
            q = np.median(v)
            s = np.maximum(1.4826 * np.median(np.abs(v - q)), 0.1)
            r[i] = np.mean(v[np.abs(v - q) < 4 * s])
    return r


def drive_corrections(phones, plan):
    """Satellite positions and base station residuals for all the phones of a drive."""
    rs = {p: dense(p) for p in phones}
    t0 = min(r["gps"][r["gps"] > 0].min() for r in rs.values())
    t1 = max(r["gps"].max() for r in rs.values())
    E = load_nav(
        sorted(
            {
                str(np.datetime64("1980-01-06") + np.timedelta64(int(x // 86400000000000), "D"))
                for x in (t0, t1)
            }
        )
    )
    glo = {int(s[1:]): l[0]["frq"] for s, l in E.items() if s[0] == "R"}
    allk = sorted(
        {
            (int(c), int(s), int(g))
            for r in rs.values()
            for c, s, g in zip(r["cons"], r["svid"], r["sig"])
        }
    )
    B = {}
    for s in plan:
        o = rinex.read_obs(
            os.path.join(config.WORK, "downloads", s["file"]),
            t0 - 200 * 10**9,
            t1 + 200 * 10**9,
            KEEP,
        )
        if len(o["t"]) < 5:
            continue
        d = base_series(o, E, np.array(s["xyz"]), allk, glo)
        if d is not None:
            B.setdefault(s["station"], dict(km=s["km"], parts=[]))["parts"].append(
                (o["t"] / 1e9, d)
            )
    res = {}
    for p, r in rs.items():
        K, S = r["K"], r["S"]
        tg = r["gps"] / 1e9
        bad = r["gps"] <= 0
        if bad.any():
            ok = ~bad
            tu = r["utc"] / 1e3
            tg = np.where(bad, np.clip(tu, tu[ok][0], tu[ok][-1]) + np.median(tg[ok] - tu[ok]), tg)

        # Position of each satellite when it sent the signal
        sp = np.full((K, S, 3), np.nan)
        dts = np.full((K, S), np.nan)
        un, inv = np.unique(r["cons"] * 1000 + r["svid"], return_inverse=True)
        for j, u in enumerate(un):
            c = np.flatnonzero(inv == j)
            sat = satname(int(u // 1000), int(u % 1000))
            P = np.nanmedian(
                np.where((r["P"][:, c] > 1e7) & (r["P"][:, c] < 5e7), r["P"][:, c], np.nan), 1
            )
            P = np.where(np.isfinite(P), P, 0.075 * C)
            tx = tg - r["toff"] - P / C
            X, d = rinex.satpos(E, sat, tx)
            X, d = rinex.satpos(E, sat, tx - np.nan_to_num(d))
            sp[:, c] = X[:, None]
            dts[:, c] = (d * C)[:, None]
        w = r["wls"]
        ok = np.isfinite(w[:, 0]) & (np.abs(np.linalg.norm(w, axis=1) - 6.371e6) < 3e4)
        x0 = np.stack([np.interp(np.arange(K), np.flatnonzero(ok), w[ok, i]) for i in range(3)], -1)
        la, lo, h = ecef2llh(x0)
        h = np.median(np.stack([h[np.clip(np.arange(K) + j, 0, K - 1)] for j in range(-15, 16)]), 0)
        Re = Renu(np.median(la), np.median(lo))
        e = georange(sp, x0)[1] @ Re.T
        el = np.degrees(np.arcsin(np.clip(e[..., 2], -1, 1)))

        # Residuals of the base stations at the seconds of the phone: code (bP) and phase (bL)
        near = sorted(B, key=lambda s: B[s]["km"])
        bP = np.full((len(near), K, S), np.nan, np.float32)
        bL = np.full((len(near), K, S), np.nan)
        for i, s in enumerate(near):
            for tb, d in B[s]["parts"]:
                ks = [k for k in d if np.isfinite(d[k][1]).any()]
                if ks:
                    ck = common_phase_clock(
                        np.stack(
                            [
                                np.where(d[k][2] > 12, d[k][1], np.nan)
                                for k in ks
                                if k[2] in (0, 3)
                            ],
                            -1,
                        )
                    )
                for j, k in enumerate(zip(r["cons"], r["svid"], r["sig"])):
                    k = tuple(int(v) for v in k)
                    if k not in d:
                        continue
                    y = interp_series(tb, smooth(tb, d[k][0]), tg)
                    bP[i, :, j] = np.where(np.isfinite(y), y, bP[i, :, j])
                    if not ks:
                        continue
                    L = d[k][1] - ck
                    q = np.isfinite(L)
                    a, b = tb[q], L[q]
                    if len(a) > 2:
                        jump = np.concatenate(
                            [[False], (np.abs(np.diff(b)) > 0.09) | (np.diff(a) > 65)]
                        )
                        seg = np.cumsum(jump)
                        n = np.clip(np.searchsorted(a, tg, side="right"), 1, len(a) - 1)
                        g = a[n] - a[n - 1]
                        f = (tg - a[n - 1]) / g
                        good = (seg[n] == seg[n - 1]) & (f > -0.02) & (f < 1.02)
                        v = np.where(good, b[n - 1] * (1 - f) + b[n] * f, np.nan)
                        bL[i, :, j] = np.where(np.isfinite(v), v, bL[i, :, j])
        res[p] = dict(
            sp=sp,
            dts=dts,
            el=el.astype(np.float32),
            trop=tropo(la[:, None], h[:, None], el),
            bP=bP,
            bL=bL,
            sta=np.array(near),
            km=np.array([B[s]["km"] for s in near]),
        )
    return res


def save(job):
    """Computes and stores the corrections of a drive."""
    for p, v in drive_corrections(*job).items():
        np.savez(os.path.join(config.WORK, "corrections", p + ".npz"), **v)


def run():
    """Corrections of every drive that has to be solved."""
    phones = {}
    plan = download.stations()
    config.folder("corrections")
    for n in trips():
        phones.setdefault(n.split("__")[1], []).append(n)
    config.parallel(save, [(v, plan[d]) for d, v in sorted(phones.items())])
