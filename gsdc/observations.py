"""Observations of a trip as [second, signal] tables, and the geometry shared by all the steps."""

import numpy as np

from .common import C, OMGE, Renu, ecef2llh, haversine, llh2ecef, load

SIGNALS = [
    "GPS_L1_CA", "GPS_L5_Q", "GLO_G1_CA", "GAL_E1_C_P", "GAL_E5A_Q", "BDS_B1_I", "BDS_B2A_P",
    "QZS_L1_CA", "QZS_L5_Q",
]

# Carrier frequency (Hz) of each signal, by its position in SIGNALS
FREQ = {
    0: 1575.42e6, 1: 1176.45e6, 2: 1602e6, 3: 1575.42e6, 4: 1176.45e6, 5: 1561.098e6, 6: 1176.45e6,
    7: 1575.42e6, 8: 1176.45e6,
}


def dense(name):
    """Observations of a trip as arrays of K seconds x S signals."""
    g = load(name)
    q = load(name, "gt")
    arrival = g["ArrivalTimeNanosSinceGpsEpoch"]
    sent = g["ReceivedSvTimeNanosSinceGpsEpoch"]
    t, ke = np.unique(g["utcTimeMillis"], return_inverse=True)
    ok = (g["sig"] >= 0) & (arrival > 0)
    key = g["ConstellationType"] * 1000000 + g["Svid"] * 100 + g["sig"]
    u, sc = np.unique(key[ok], return_inverse=True)
    K, S = len(t), len(u)
    r = dict(name=name, utc=t, cons=u // 1000000, svid=u % 1000000 // 100, sig=u % 100, K=K, S=S)

    # If a signal is repeated within a second, the strongest one wins
    o = np.argsort(np.nan_to_num(g["Cn0DbHz"][ok], nan=-1), kind="stable")
    kk, ss, ix = ke[ok][o], sc[o], np.flatnonzero(ok)[o]

    def D(c, fill=np.nan, dt=float):
        a = np.full((K, S), fill, dt)
        a[kk, ss] = g[c][ix]
        return a

    r["P"] = D("RawPseudorangeMeters")
    r["Dr"] = D("PseudorangeRateMetersPerSecond")
    r["L"] = D("AccumulatedDeltaRangeMeters")
    r["st"] = D("AccumulatedDeltaRangeState", 0, np.int64)
    r["state"] = D("State", 0, np.int64)
    r["cn"] = D("Cn0DbHz")
    r["sv"] = np.stack([D(f"SvVelocity{c}EcefMetersPerSecond") for c in "XYZ"], -1)
    r["sb"] = D("SvClockBiasMeters")
    r["sd"] = D("SvClockDriftMetersPerSecond")
    r["isrb"] = D("IsrbMeters")
    r["ion"] = D("IonosphericDelayMeters")
    r["tro"] = D("TroposphericDelayMeters")

    # Offset (s) of each second between the arrival times and the pseudoranges
    q0 = (
        (arrival > 0)
        & (sent > 0)
        & np.isfinite(g["RawPseudorangeMeters"])
        & np.isin(g["ConstellationType"], (1, 6))
        & ((g["State"] & 8) > 0)
    )
    d0 = (arrival - sent).astype(float) / 1e9 - g["RawPseudorangeMeters"] / C
    d0[~q0 | (np.abs(d0) > 0.5)] = np.nan
    of = np.full(K, np.nan)
    oo = np.argsort(ke, kind="stable")
    kb = np.searchsorted(ke[oo], np.arange(K + 1))
    for i in range(K):
        v = d0[oo[kb[i]:kb[i + 1]]]
        v = v[np.isfinite(v)]
        of[i] = np.median(v) if len(v) else np.nan
    qf = np.isfinite(of)
    r["toff"] = np.interp(np.arange(K), np.flatnonzero(qf), of[qf]) if qf.any() else np.zeros(K)
    e = np.zeros(K, np.int64)
    e[ke[arrival > 0]] = arrival[arrival > 0]
    r["gps"] = e
    r["t"] = (t - t[0]) / 1000.0
    w = np.full((K, 3), np.nan)
    w[ke] = np.stack([g[f"WlsPosition{c}EcefMeters"] for c in "XYZ"], -1)
    r["wls"] = w
    if q is not None:
        X = llh2ecef(q["LatitudeDegrees"], q["LongitudeDegrees"], q["AltitudeMeters"])
        j = np.clip(np.searchsorted(q["utc"], t), 0, len(q["utc"]) - 1)
        m = q["utc"][j] == t
        r["gt"] = np.full((K, 3), np.nan)
        r["gt"][m] = X[j[m]]
        r["bear"] = np.full(K, np.nan)
        r["bear"][m] = q["BearingDegrees"][j[m]]
        r["speed"] = np.full(K, np.nan)
        r["speed"][m] = q["SpeedMps"][j[m]]
    return r


def georange(sp, x):
    """Distance (with the rotation of the Earth) and direction from x to every satellite."""
    d = sp - x[:, None, :]
    r = np.linalg.norm(d, axis=-1)
    return (
        r + OMGE * (sp[..., 0] * x[:, None, 1] - sp[..., 1] * x[:, None, 0]) / C, d / r[..., None]
    )


def wavelengths(sig):
    """Carrier wavelength (m) of each signal."""
    return np.array([C / FREQ[int(s)] for s in sig])


def closest(ok):
    """Position of the closest True to each element."""
    k = np.arange(len(ok))
    i = np.flatnonzero(ok)
    if len(i) == 0:
        return k
    j = np.clip(np.searchsorted(i, k), 0, len(i) - 1)
    a, b = i[j], i[np.maximum(j - 1, 0)]
    return np.where(np.abs(a - k) <= np.abs(k - b), a, b)


def to_car(e, h):
    """Directions e (east, north, up) in the axes of a car with heading h: forward, right, up."""
    s, c = np.sin(h)[:, None], np.cos(h)[:, None]
    return np.stack([e[..., 0] * s + e[..., 1] * c, e[..., 0] * c - e[..., 1] * s, e[..., 2]], -1)


def heading(v, Re, vmin=2.0):
    """Heading (rad) and speed of the car. Below vmin, the closest heading measured in motion."""
    e = v @ Re.T
    sp = np.hypot(e[:, 0], e[:, 1])
    return np.arctan2(e[:, 0], e[:, 1])[closest(sp > vmin)], sp


def car_axes(r, p, v):
    """Direction of every satellite in car axes (forward, right, up) and speed of the car."""
    la, lo, _ = ecef2llh(np.median(p, 0))
    Re = Renu(la, lo)
    e = np.nan_to_num(georange(r["sp"], p)[1] @ Re.T)
    h, sp = heading(v, Re)
    return to_car(e, h), sp


def horizontal_error(r, p):
    """Horizontal distance (m) between positions p and the ground truth."""
    a = ecef2llh(p)
    b = ecef2llh(r["gt"])
    return haversine(a[0], a[1], b[0], b[1])
