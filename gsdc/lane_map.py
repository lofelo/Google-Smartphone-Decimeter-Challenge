"""Step 6: where the lanes are and at what height, taken from the real routes of the training trips.

The routes of the drive being solved are never used, nor those of other phones in the same car.
"""

import datetime
import os

import numpy as np
from scipy.spatial import cKDTree

from . import config
from .common import Renu, ecef2llh, llh2ecef, load, names


def densify(t, e, step=2.0):
    """Points every 2 m along a route, by cubic interpolation, and their heading."""
    v = np.gradient(e, t, axis=0)
    d = np.linalg.norm(np.diff(e, axis=0), axis=1)
    dt = np.diff(t)
    P, H = [], []
    for k in np.flatnonzero((dt < 1.6) & (d > 0.3) & (d < 60)):
        n = max(int(np.ceil(d[k] / step)), 1)
        s = (np.arange(n) / n)[:, None]
        h = dt[k]
        a = 2 * s**3 - 3 * s**2 + 1
        b = s**3 - 2 * s**2 + s
        c = -2 * s**3 + 3 * s**2
        g = s**3 - s**2
        x = a * e[k] + b * h * v[k] + c * e[k + 1] + g * h * v[k + 1]
        w = (
            (6 * s**2 - 6 * s) * e[k]
            + (3 * s**2 - 4 * s + 1) * h * v[k]
            + (-6 * s**2 + 6 * s) * e[k + 1]
            + (3 * s**2 - 2 * s) * h * v[k + 1]
        )
        P.append(x)
        H.append(np.arctan2(w[:, 0], w[:, 1]))
    if not P:
        return np.zeros((0, 3)), np.zeros(0)
    return np.concatenate(P), np.concatenate(H)


def run():
    """Joins the ground truth of all the training trips in a single file."""
    X, H, D, N = [], [], [], []
    for n in names("train"):
        g = load(n, "gt")
        if g is None:
            continue
        x = llh2ecef(g["LatitudeDegrees"], g["LongitudeDegrees"], g["AltitudeMeters"])
        ok = np.isfinite(x[:, 0])
        x = x[ok]
        t = g["utc"][ok] / 1e3
        s = np.argsort(t)
        t, x = t[s], x[s]
        u = np.concatenate([[True], np.diff(t) > 0.05])
        t, x = t[u], x[u]
        la, lo, _ = ecef2llh(x[0])
        Re = Renu(la, lo)
        p, h = densify(t, (x - x[0]) @ Re.T)
        X.append(p @ Re + x[0])
        H.append(h)
        D.append(np.full(len(p), len(N)))
        N.append(n.split("__")[1])
    np.savez(
        os.path.join(config.WORK, "lanes.npz"),
        x=np.concatenate(X),
        h=np.concatenate(H).astype(np.float32),
        d=np.concatenate(D).astype(np.int32),
        drives=np.array(N),
    )


def same_drive(a, b):
    """True if two drives started less than 45 minutes apart: it could be the same car."""
    t = [datetime.datetime.strptime(d[:16], "%Y-%m-%d-%H-%M") for d in (a, b)]
    return abs((t[0] - t[1]).total_seconds()) < 45 * 60


_routes = None


def routes():
    """Points of the map: position x, heading h and trip number d."""
    global _routes
    if _routes is None:
        with np.load(os.path.join(config.WORK, "lanes.npz")) as z:
            _routes = {k: z[k] for k in z.files}
    return _routes


def solved_routes(folder, name, cmin):
    """Routes of other test trips already solved, only where the confidence reaches cmin."""
    o = []
    for f in sorted(os.listdir(folder)):
        if same_drive(f.split("__")[1], name.split("__")[1]):
            continue
        with np.load(os.path.join(folder, f)) as z:
            p, te, c = z["p"], z["te"], z["conf"]
        x0 = np.median(p, 0)
        la, lo, _ = ecef2llh(x0)
        Re = Renu(la, lo)
        e = (p - x0) @ Re.T
        b = np.flatnonzero(np.diff(np.concatenate([[0], (c >= cmin).astype(int), [0]])))
        parts = [densify(te[i:j], e[i:j]) for i, j in zip(b[::2], b[1::2]) if j - i >= 5]
        if parts:
            q, h = map(np.concatenate, zip(*parts))
            o.append((q @ Re + x0, h))
    return o


class Map:
    """Points of other routes near the trajectory p. extra: more routes (position, heading)."""

    def __init__(self, name, p, extra=()):
        M = routes()
        bad = [i for i, d in enumerate(M["drives"]) if same_drive(d, name.split("__")[1])]
        self.x0 = np.median(p, 0)
        la, lo, _ = ecef2llh(self.x0)
        self.Re = Renu(la, lo)
        q = ~np.isin(M["d"], bad) & (np.linalg.norm(M["x"] - self.x0, axis=1) < 1e5)
        X = np.concatenate([M["x"][q]] + [e[0] for e in extra])
        H = np.concatenate([M["h"][q]] + [e[1] for e in extra])
        D = np.concatenate(
            [M["d"][q]] + [np.full(len(e[0]), 100000 + j) for j, e in enumerate(extra)]
        )
        self.n = 0
        if len(X) == 0:
            return
        near = cKDTree(p[np.isfinite(p[:, 0])]).query(X, distance_upper_bound=45.0)[0] < 45.0
        self.n = int(near.sum())
        if self.n:
            self.e = (X[near] - self.x0) @ self.Re.T
            self.h = H[near]
            u, self.d = np.unique(D[near], return_inverse=True)
            self.nd = len(u)
            self.T = cKDTree(self.e[:, :2])
            self.iz = np.arange(0, self.n, 3)
            self.TZ = cKDTree(self.e[self.iz, :2])

    def heights(self, pe, hd, R=20.0, dh=0.35, k=320):
        """Height of the road over each point, from the nearby routes, and its error."""
        K = len(pe)
        dz = np.zeros(K)
        sg = np.full(K, np.inf)
        if not self.n or K == 0:
            return dz, sg
        dd, ii = self.TZ.query(pe[:, :2], k=min(k, len(self.iz)), distance_upper_bound=R)
        i, c = np.nonzero(np.isfinite(dd))
        if len(i) == 0:
            return dz, sg
        j = self.iz[ii[i, c]]
        a = np.abs((self.h[j] - hd[i] + np.pi) % (2 * np.pi) - np.pi)
        op = a > np.pi - dh
        q = (a < dh) | op
        i, j, op = i[q], j[q], op[q]
        if len(i) == 0:
            return dz, sg
        D = self.e[j] - pe[i]
        sn, cs = np.sin(self.h[j]), np.cos(self.h[j])
        lat = np.abs(-D[:, 0] * cs + D[:, 1] * sn)
        lon = np.abs(D[:, 0] * sn + D[:, 1] * cs)
        g = (lon < 7.0) & (np.abs(D[:, 2]) < 7.0)
        i, D, lat, op = i[g], D[g], lat[g], op[g]
        if len(i) == 0:
            return dz, sg
        sd = np.where(
            op,
            np.where(lat < 14, np.hypot(0.13, 0.015 * lat), 0.45),
            np.where(lat < 9, np.hypot(0.08, 0.035 * lat), 0.45),
        )
        w = 1 / sd**2
        add = lambda x: np.bincount(i, x, K)
        W0 = add(w)
        Z = add(w * D[:, 2]) / np.maximum(W0, 1e-12)
        for _ in range(6):
            r = w / (1 + ((D[:, 2] - Z[i]) / (2.0 * sd)) ** 2) ** 2
            W0 = add(r)
            Z = add(r * D[:, 2]) / np.maximum(W0, 1e-12)
        sp = np.sqrt(add(r * (D[:, 2] - Z[i]) ** 2) / np.maximum(W0, 1e-12))
        mn = np.full(K, np.inf)
        np.minimum.at(mn, i, sd)
        m = np.isfinite(mn)
        dz[m] = Z[m]
        sg[m] = np.hypot(mn[m], sp[m])
        return dz, sg

    def query(self, pe, hd, R=9.0, dh=0.35, k=160):
        """Nearest point of every route: index, offset to the left, height, normal."""
        if not self.n or len(pe) == 0:
            return None
        dd, ii = self.T.query(pe[:, :2], k=min(k, self.n), distance_upper_bound=R)
        i, c = np.nonzero(np.isfinite(dd))
        j = ii[i, c]
        if len(i) == 0:
            return None
        a = (self.h[j] - hd[i] + np.pi) % (2 * np.pi) - np.pi
        q = np.abs(a) < dh
        i, j = i[q], j[q]
        if len(i) == 0:
            return None
        n = np.stack([-np.cos(self.h[j]), np.sin(self.h[j])], -1)
        D = self.e[j] - pe[i]
        lat = (n * D[:, :2]).sum(1)
        lon = np.abs(D[:, 0] * np.sin(self.h[j]) + D[:, 1] * np.cos(self.h[j]))
        key = i.astype(np.int64) * self.nd + self.d[j]
        o = np.lexsort((lon, key))
        _, f = np.unique(key[o], return_index=True)
        o = o[f]
        g = lon[o] < 2.5
        o = o[g]
        return i[o], lat[o], D[o, 2], n[o]


class LanePrior:
    """Pulls the trajectory towards the lanes and the road height, as a factor for fusion.solve.

    sl: spread of the routes in a lane (m); sn: more tolerance in the first iterations (m);
    Tl, Tz: seconds between independent samples, sideways and in height.
    """

    def __init__(
        self, M, sl=0.35, Tl=8.0, Tz=15.0, sn=(0.6, 0.4, 0.3, 0.2), w0=0.05, it0=1, vmin=2.0,
        sz0=0.05,
    ):
        self.M = M
        self.sl, self.Tl, self.Tz, self.sn, self.w0, self.it0, self.vmin, self.sz0 = (
            sl, Tl, Tz, sn, w0, it0, vmin, sz0
        )

    def terms(self, pe, vE, it):
        """Sideways distance to the most likely lane, its direction and its weight."""
        K = len(pe)
        sp = np.hypot(vE[:, 0], vE[:, 1])
        m = np.flatnonzero(sp > self.vmin)
        Q = self.M.query(pe[m], np.arctan2(vE[m, 0], vE[m, 1])) if self.M.n else None
        if Q is None:
            return None
        i, lat, dz, n = Q
        i = m[i]
        q = np.abs(dz) < (6.0 if it < 4 else 2.5)
        i, lat, n = i[q], lat[q], n[q]
        add = lambda w: np.bincount(i, w, K)
        sn = self.sn[min(it, len(self.sn) - 1)]
        r = np.exp(-0.5 * lat**2 / (self.sl**2 + sn**2))
        R = add(r)
        L = add(r * lat) / np.maximum(R, 1e-12)
        nx, ny = add(r * n[:, 0]), add(r * n[:, 1])
        h = np.hypot(nx, ny) + 1e-12
        wl = R / (R + self.w0) / (self.sl**2 * (1 + 1 / np.maximum(R, 1)) / 1.5 * self.Tl)
        return L, np.stack([nx / h, ny / h], -1), wl * (R > 1e-6)

    def __call__(self, p, v, it, Re, x0):
        if it < self.it0 or not self.M.n:
            return None
        pe = (p @ Re + x0 - self.M.x0) @ self.M.Re.T
        K = len(p)
        H = np.zeros((K, 3, 3))
        d = np.zeros((K, 3))
        q = self.terms(pe, v, it)
        if q is not None:
            L, n, wl = q
            H[:, :2, :2] = wl[:, None, None] * n[:, :, None] * n[:, None]
            d[:, :2] = L[:, None] * n
        if it < 3 or (it - self.it0) % 3 == 0 or (not hasattr(self, "zt")):
            sp = np.hypot(v[:, 0], v[:, 1])
            m = np.flatnonzero(sp > self.vmin)
            self.zt = pe[:, 2].copy()
            self.zw = np.zeros(K)
            dz, sg = self.M.heights(pe[m], np.arctan2(v[m, 0], v[m, 1]))
            g = np.isfinite(sg)
            self.zt[m[g]] = pe[m[g], 2] + dz[g]
            self.zw[m[g]] = 1 / (np.hypot(sg[g], self.sz0) ** 2 * self.Tz)
            self.zs = np.where(self.zw > 0, 1 / np.sqrt(np.maximum(self.zw * self.Tz, 1e-12)), 1.0)
        r = self.zt - pe[:, 2]
        gz = 1.0 if it < 5 else 1 / (1 + (r / (5 * self.zs)) ** 2)
        H[:, 2, 2] = self.zw * gz
        d[:, 2] = r
        return H, d


def fix_prior(M, p, v, te, T, sl=0.38, Tl=8.0, Tz=15.0, el=0.03, ez=0.02, vmin=2.0):
    """The lanes and the height of the road as a prior for the grid of ambiguity.py."""
    if not M.n:
        return None
    pe = (p - M.x0) @ M.Re.T
    vE = v @ M.Re.T
    sp = np.hypot(vE[:, 0], vE[:, 1])
    iw = np.floor((te - te[0]) / T).astype(int)
    nw = iw[-1] + 1
    m = np.flatnonzero(sp > vmin)
    Q = M.query(pe[m], np.arctan2(vE[m, 0], vE[m, 1]))
    zz, zs = M.heights(pe[m], np.arctan2(vE[m, 0], vE[m, 1]))
    hz = np.zeros(len(p))
    hs = np.full(len(p), np.inf)
    hz[m] = zz
    hs[m] = zs
    if Q is None:
        Q = np.zeros(0, int), np.zeros(0), np.zeros(0), np.zeros((0, 2))
    i, la, dz, n = Q
    i = m[i]
    q = np.abs(dz) < 4.0
    i, la, dz, n = i[q], la[q], dz[q], n[q]
    o = np.argsort(i, kind="stable")
    i, la, dz, n = i[o], la[o], dz[o], n[o]
    a = np.searchsorted(i, np.arange(len(p) + 1))
    W = [[] for _ in range(nw)]
    for k in np.flatnonzero((np.diff(a) > 0) | np.isfinite(hs)):
        W[iw[k]].append(k)
    if not any(W):
        return None

    def f(w, gx, gy, gz):
        ks = W[w]
        if not ks:
            return None
        ks = ks if len(ks) <= 3 else [ks[len(ks) // 6], ks[len(ks) // 2], ks[-1 - len(ks) // 6]]
        c = T * min(1.0, len(W[w]) / max((iw == w).sum(), 1)) / len(ks)
        E = np.zeros((len(gx), len(gy), 1), np.float32)
        Z = np.zeros((1, 1, len(gz)), np.float32)
        for k in ks:
            s = slice(a[k], a[k + 1])
            l, nn = la[s], n[s]
            if len(l):
                r = l[None, None] - (gx[:, None, None] * nn[:, 0] + gy[None, :, None] * nn[:, 1])
                E[..., 0] += (c / Tl * np.log(np.exp(-0.5 * (r / sl) ** 2).mean(-1) + el)).astype(
                    np.float32
                )
            if np.isfinite(hs[k]):
                Z[0, 0] += (
                    c / Tz * np.log(np.exp(-0.5 * ((gz - hz[k]) / np.hypot(hs[k], 0.05)) ** 2) + ez)
                ).astype(np.float32)
        return E + Z

    return f
