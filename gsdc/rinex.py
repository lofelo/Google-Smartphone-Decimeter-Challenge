"""Reads base station observations (Hatanaka RINEX 2 and 3) and satellite orbits (RINEX 3)."""

import gzip

import numba as nb
import numpy as np

from .common import C

GPS0 = np.datetime64("1980-01-06T00:00:00", "ns")

# Clock and orbit parameters of a satellite, in the order of the file
ORBIT = (
    "af0", "af1", "af2", "iode", "crs", "dn", "M0", "cuc", "e", "cus", "sqA", "toe", "cic", "Om0",
    "cis", "i0", "crc", "om", "Omd", "idot",
)


def gps_time(text):
    """GPS time (ns) of a date written as year month day hour minute second."""
    *date, s = text.split()
    y, mo, d, h, m = map(int, date)
    start = np.datetime64(f"{2000 + y % 100}-{mo:02d}-{d:02d}T{h:02d}:{m:02d}", "ns")
    return int((start - GPS0).astype(np.int64)) + round(float(s) * 1e9)


def open_text(path):
    """Text of a file compressed with gzip or with compress (.Z)."""
    with open(path, "rb") as f:
        b = f.read()
    if b[:2] == b"\x1f\x8b":
        b = gzip.decompress(b)
    elif b[:2] == b"\x1f\x9d":
        b = unlzw(b)
    return b.decode("ascii", "replace")


@nb.njit(cache=True)
def _lzw(d, maxb, block, out):
    """LZW decompression, with the same algorithm as Mark Adler's unlzw."""
    prefix = np.zeros(65536, np.int32)
    suffix = np.zeros(65536, np.uint8)
    st = np.zeros(65536, np.uint8)
    for i in range(256):
        suffix[i] = i
    total = len(d) * 8 - 24
    bits = 9
    mask = 511
    end = 256 if block else 255
    start = 0
    n = 0
    c = (int(d[0]) | int(d[1]) << 8 | int(d[2]) << 16) & mask
    pos = 9
    prev = c
    final = c
    out[n] = c
    n += 1
    while pos + bits <= total:
        if end >= mask and bits < maxb:
            r = (pos - start) % (bits * 8)
            if r:
                pos += bits * 8 - r
            start = pos
            bits += 1
            mask = (mask << 1) + 1
            if pos + bits > total:
                break
        q = pos >> 3
        code = (int(d[q]) | int(d[q + 1]) << 8 | int(d[q + 2]) << 16) >> (pos & 7) & mask
        pos += bits
        if code == 256 and block:
            r = (pos - start) % (bits * 8)
            if r:
                pos += bits * 8 - r
            start = pos
            bits = 9
            mask = 511
            if pos + bits > total:
                break
            q = pos >> 3
            code = (int(d[q]) | int(d[q + 1]) << 8 | int(d[q + 2]) << 16) >> (pos & 7) & mask
            pos += bits
            end = 256
            prev = code
            final = code
            out[n] = code
            n += 1
            continue
        temp = code
        m = 0
        if code > end:
            st[m] = final
            m += 1
            code = prev
        while code >= 256:
            st[m] = suffix[code]
            m += 1
            code = prefix[code]
        st[m] = suffix[code]
        m += 1
        final = suffix[code]
        if end < (1 << maxb) - 1:
            end += 1
            prefix[end] = prev
            suffix[end] = final
        prev = temp
        for k in range(m - 1, -1, -1):
            out[n] = st[k]
            n += 1
    return n


def unlzw(data):
    """Content of a .Z file."""
    d = np.frombuffer(data[3:] + b"\x00\x00\x00", np.uint8)
    out = np.empty(len(d) * 30 + 1000, np.uint8)
    n = _lzw(d, data[2] & 0x1f, bool(data[2] & 0x80), out)
    return out[:n].tobytes()


def _merge(old, new):
    """Applies the changes of a Hatanaka line to the previous line."""
    o = list(old.ljust(len(new)))
    for i, ch in enumerate(new):
        if ch == " ":
            continue
        o[i] = " " if ch == "&" else ch
    return "".join(o)


def read_obs(path, t0, t1, keep):
    """Observations of the types in keep between the GPS times t0 and t1 (ns)."""
    L = open_text(path).replace("\r", "").split("\n")
    ver = float(L[2][:9])
    types = {}
    i = 3
    while "END OF HEADER" not in L[i]:
        l = L[i]
        i += 1
        if l[60:].startswith("SYS / # / OBS TYPES"):
            if l[0] != " ":
                system = l[0]
            types.setdefault(system, []).extend(l[7:58].split())
        elif l[60:].startswith("# / TYPES OF OBSERV"):
            for s in "GREJCSI":
                types.setdefault(s, []).extend(l[6:60].split())
    index = {s: [(j, t) for j, t in enumerate(v) if t in keep] for s, v in types.items()}

    # Columns of an epoch line: date, number of satellites and names of the satellites
    a, b, c, d = (2, 29, 32, 41) if ver >= 3 else (1, 26, 29, 32)
    i += 1
    line = ""
    arcs = {}
    times = []
    out = {}
    while i < len(L) and L[i].strip():
        line = " " + L[i][1:] if L[i][0] in "&>" else _merge(line, L[i])
        n = int(line[c:c + 3])
        if line[c - 1] > "1":
            # A comment or an event, not an epoch
            i += 1 + n
            continue
        t = gps_time(line[a:b])
        if t > t1:
            break
        if t >= t0:
            times.append(t)
        sats = [line[d + 3 * k:d + 3 + 3 * k] for k in range(n)]
        sats = [("G" if s[0] == " " else s[0]) + s[1:].replace(" ", "0") for s in sats]
        new = {}

        # The line after the epoch is the receiver clock. Then there is one line for each satellite
        for s, l in zip(sats, L[i + 2:i + 2 + n]):
            m = len(types[s[0]])
            v = new[s] = arcs.get(s, [None] * m)
            for j, w in zip(range(m), l.split(" ") + [""] * m):
                # Stored as differences from the previous ones: [order, count, differences]
                if w == "":
                    v[j] = None
                elif w[1:2] == "&":
                    v[j] = [int(w[0]), 0, [int(w[2:])]]
                else:
                    q = v[j]
                    u = q[2]
                    if q[1] < q[0]:
                        q[1] += 1
                        u.append(int(w))
                    else:
                        u[-1] = int(w)
                    for k in range(len(u) - 2, -1, -1):
                        u[k] += u[k + 1]
            if t >= t0:
                for j, w in index[s[0]]:
                    if v[j] is not None:
                        out.setdefault((s, w), []).append((len(times) - 1, v[j][2][0] / 1000.0))
        arcs = new
        i += 2 + n
    obs = {}
    for k, v in out.items():
        x = np.full(len(times), np.nan)
        x[[q[0] for q in v]] = [q[1] for q in v]
        obs[k] = x
    return dict(ver=ver, t=np.array(times, np.int64), obs=obs)


def _f(s):
    """Number in Fortran format."""
    s = s.strip().replace("D", "E").replace("d", "e")
    return float(s) if s else 0.0


def read_nav(path):
    """Broadcast orbits: {satellite: [parameters at different times]}."""
    L = [l for l in open_text(path).split("END OF HEADER", 1)[1].split("\n") if l.strip()]
    E = {}
    i = 0
    while i < len(L):
        s = L[i][:3].replace(" ", "0")
        n = 3 if s[0] in "RS" else 7
        toc = gps_time(L[i][4:23]) / 1e9
        q = (
            [_f(L[i][23 + 19 * k:42 + 19 * k]) for k in range(3)]
            + [_f(l[4 + 19 * j:23 + 19 * j]) for l in L[i + 1:i + 1 + n] for j in range(4)]
        )
        i += 1 + n

        # GLONASS (R) gives position, velocity and acceleration. The others, the shape of the orbit
        if s[0] in "RS":
            e = dict(
                toc=toc, a0=q[0], a1=q[1], x=np.array(q[3::4]) * 1e3, v=np.array(q[4::4]) * 1e3,
                a=np.array(q[5::4]) * 1e3, frq=q[10],
            )
        else:
            e = dict(zip(ORBIT, q), toc=toc)
        E.setdefault(s, []).append(e)
    return E


def sat_kepler(e, t, sys):
    """Position (ECEF) and clock (s) of a GPS, Galileo, BeiDou or QZSS satellite at the times t."""
    mu = 3.986005e14 if sys in "GJ" else 3.986004418e14
    we = 7.2921151467e-5 if sys != "C" else 7.292115e-5
    wk = 604800.0
    tt = t - 14.0 if sys == "C" else t
    tow = np.mod(tt, wk)
    tk = tow - e["toe"]
    tk = tk - wk * np.round(tk / wk)
    A = e["sqA"] ** 2
    n = np.sqrt(mu / A**3) + e["dn"]
    M = e["M0"] + n * tk
    E = M
    for _ in range(12):
        E = E - (E - e["e"] * np.sin(E) - M) / (1 - e["e"] * np.cos(E))
    nu = np.arctan2(np.sqrt(1 - e["e"] ** 2) * np.sin(E), np.cos(E) - e["e"])
    ph = nu + e["om"]
    s2, c2 = np.sin(2 * ph), np.cos(2 * ph)
    u = ph + e["cus"] * s2 + e["cuc"] * c2
    r = A * (1 - e["e"] * np.cos(E)) + e["crs"] * s2 + e["crc"] * c2
    inc = e["i0"] + e["cis"] * s2 + e["cic"] * c2 + e["idot"] * tk
    x, y = r * np.cos(u), r * np.sin(u)
    if sys == "C" and e["i0"] < 0.5:
        # Geostationary satellites of BeiDou
        O = e["Om0"] + e["Omd"] * tk - we * e["toe"]
        X = x * np.cos(O) - y * np.cos(inc) * np.sin(O)
        Y = x * np.sin(O) + y * np.cos(inc) * np.cos(O)
        Z = y * np.sin(inc)
        f = np.radians(-5.0)
        Yr = Y * np.cos(f) + Z * np.sin(f)
        Zr = -Y * np.sin(f) + Z * np.cos(f)
        g = we * tk
        P = np.stack([X * np.cos(g) + Yr * np.sin(g), -X * np.sin(g) + Yr * np.cos(g), Zr], -1)
    else:
        O = e["Om0"] + (e["Omd"] - we) * tk - we * e["toe"]
        P = np.stack(
            [
                x * np.cos(O) - y * np.cos(inc) * np.sin(O),
                x * np.sin(O) + y * np.cos(inc) * np.cos(O),
                y * np.sin(inc),
            ],
            -1,
        )
    dtc = tt - e["toc"]
    rel = -2 * np.sqrt(mu) * e["sqA"] * e["e"] * np.sin(E) / C**2
    return P, e["af0"] + e["af1"] * dtc + e["af2"] * dtc**2 + rel


def sat_glonass(e, t, leap=18.0):
    """Position and clock of a GLONASS satellite, by numerical integration of its orbit."""
    mu, J2, we, ae = 3.9860044e14, 1.0826257e-3, 7.292115e-5, 6378136.0
    te = e["toc"] + leap
    T = np.atleast_1d(t) - te
    out = np.zeros((len(T), 3))

    def f(y):
        x, v = y[:3], y[3:]
        r = np.linalg.norm(x)
        a = -mu / r**3
        b = 1.5 * J2 * mu * ae**2 / r**5
        z2 = 5 * x[2] ** 2 / r**2
        return np.array(
            [
                v[0],
                v[1],
                v[2],
                a * x[0] - b * x[0] * (1 - z2) + we**2 * x[0] + 2 * we * v[1] + e["a"][0],
                a * x[1] - b * x[1] * (1 - z2) + we**2 * x[1] - 2 * we * v[0] + e["a"][1],
                a * x[2] - b * x[2] * (3 - z2) + e["a"][2],
            ]
        )

    for idx in (np.flatnonzero(T >= 0), np.flatnonzero(T < 0)):
        idx = idx[np.argsort(np.abs(T[idx]))]
        y = np.concatenate([e["x"], e["v"]])
        c = 0.0
        for k in idx:
            while abs(T[k] - c) > 1e-9:
                h = np.clip(T[k] - c, -30, 30)
                k1 = f(y)
                k2 = f(y + h / 2 * k1)
                k3 = f(y + h / 2 * k2)
                k4 = f(y + h * k3)
                y = y + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
                c += h
            out[k] = y[:3]
    return out, e["a0"] + e["a1"] * T


def satpos(E, sat, t):
    """Position and clock of a satellite at the times t, or NaN if they are unknown."""
    t = np.atleast_1d(np.asarray(t, float))
    P = np.full((len(t), 3), np.nan)
    dts = np.full(len(t), np.nan)
    L = E.get(sat)
    if not L:
        return P, dts
    s = sat[0]
    ref = np.array([x["toc"] + (18.0 if s == "R" else 0) for x in L])
    lim = 1860 if s == "R" else 14400 if s == "E" else 7300
    j = np.abs(t[:, None] - ref[None]).argmin(1)
    for q in np.unique(j):
        m = (j == q) & (np.abs(t - ref[q]) < lim)
        if not m.any():
            continue
        P[m], dts[m] = sat_glonass(L[q], t[m]) if s == "R" else sat_kepler(L[q], t[m], s)
    return P, dts
