"""Shared helpers: loading trips, coordinates and the competition metric."""

import glob
import os

import numpy as np

from . import config

# WGS84 ellipsoid, speed of light (m/s) and Earth rotation rate (rad/s)
A = 6378137.0
F = 1 / 298.257223563
E2 = F * (2 - F)
C = 299792458.0
OMGE = 7.2921151467e-5


def names(split=""):
    """All trips, named <split>__<drive>__<phone>. split can be "train" or "test"."""
    n = sorted(
        os.path.basename(f)[:-len("__gnss.npz")]
        for f in glob.glob(os.path.join(config.WORK, "trips", "*__gnss.npz"))
    )
    return [x for x in n if x.startswith(split)]


def trips(split=""):
    """Trips to solve: from December 2020 on. The older ones only help to draw the lane map."""
    return [n for n in names(split) if n.split("__")[1] > "2020-12"]


def load(name, kind="gnss"):
    """Prepared data of a trip: "gnss", "imu" or "gt" (ground truth). None if it does not exist."""
    f = os.path.join(config.WORK, "trips", f"{name}__{kind}.npz")
    if not os.path.exists(f):
        return None
    with np.load(f) as z:
        return {k: z[k] for k in z.files}


def llh2ecef(lat, lon, h):
    """Latitude, longitude (degrees) and height (m) to ECEF coordinates."""
    la, lo = np.radians(lat), np.radians(lon)
    N = A / np.sqrt(1 - E2 * np.sin(la) ** 2)
    return np.stack(
        [
            (N + h) * np.cos(la) * np.cos(lo),
            (N + h) * np.cos(la) * np.sin(lo),
            (N * (1 - E2) + h) * np.sin(la),
        ],
        -1,
    )


def ecef2llh(x):
    """ECEF coordinates to latitude, longitude (degrees) and height (m)."""
    x = np.asarray(x, float)
    X, Y, Z = x[..., 0], x[..., 1], x[..., 2]
    p = np.hypot(X, Y)
    lat = np.arctan2(Z, p * (1 - E2))
    for _ in range(6):
        N = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
        h = p / np.cos(lat) - N
        lat = np.arctan2(Z, p * (1 - E2 * N / (N + h)))
    N = A / np.sqrt(1 - E2 * np.sin(lat) ** 2)
    return np.degrees(lat), np.degrees(np.arctan2(Y, X)), p / np.cos(lat) - N


def Renu(lat, lon):
    """Rotation matrix from ECEF to east, north, up."""
    la, lo = np.radians(lat), np.radians(lon)
    return np.array(
        [
            [-np.sin(lo), np.cos(lo), 0],
            [-np.sin(la) * np.cos(lo), -np.sin(la) * np.sin(lo), np.cos(la)],
            [np.cos(la) * np.cos(lo), np.cos(la) * np.sin(lo), np.sin(la)],
        ]
    )


def haversine(la1, lo1, la2, lo2, R=6371000.0):
    """Distance (m) between points given in degrees."""
    la1, lo1, la2, lo2 = map(np.radians, (la1, lo1, la2, lo2))
    a = np.sin((la2 - la1) / 2) ** 2 + np.cos(la1) * np.cos(la2) * np.sin((lo2 - lo1) / 2) ** 2
    return 2 * R * np.arcsin(np.sqrt(a))


def score(err):
    """Competition metric of a trip: average of the 50th and 95th percentiles of the error."""
    err = np.asarray(err)
    err = err[np.isfinite(err)]
    return 0.5 * (np.percentile(err, 50) + np.percentile(err, 95))
