"""Last step: writes the CSV that Kaggle expects."""

import csv
import glob
import os

import numpy as np

from . import config
from .common import ecef2llh


def write(path):
    """One row per second, in the same order as sample_submission.csv."""
    with open(os.path.join(config.DATA, "sample_submission.csv"), newline="") as f:
        head, *rows = csv.reader(f)
    where = {}
    for file in (
        glob.glob(os.path.join(config.WORK, "final", "second", "*.npz"))
        + glob.glob(os.path.join(config.WORK, "final", "rest", "*.npz"))
    ):
        with np.load(file) as z:
            lat, lon, _ = ecef2llh(z["pu"])
            trip = "/".join(os.path.basename(file)[:-4].split("__")[1:])
            where.update({(trip, str(t)): (a, b) for t, a, b in zip(z["utc"], lat, lon)})
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(head)
        for trip, t, *_ in rows:
            lat, lon = where[trip, t]
            w.writerow([trip, t, f"{lat:.10f}", f"{lon:.10f}"])
