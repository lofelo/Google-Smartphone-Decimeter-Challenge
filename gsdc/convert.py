"""Step 1: turns the CSV files of the dataset into compact .npz files."""

import glob
import os

import numpy as np
import pandas as pd

from . import config
from .observations import SIGNALS

INTEGERS = [
    "utcTimeMillis",
    "Svid",
    "State",
    "AccumulatedDeltaRangeState",
    "ConstellationType",
    "ArrivalTimeNanosSinceGpsEpoch",
    "ReceivedSvTimeNanosSinceGpsEpoch",
]
FLOATS = [
    "Cn0DbHz", "PseudorangeRateMetersPerSecond", "AccumulatedDeltaRangeMeters",
    "RawPseudorangeMeters", "SvVelocityXEcefMetersPerSecond", "SvVelocityYEcefMetersPerSecond",
    "SvVelocityZEcefMetersPerSecond", "SvClockBiasMeters", "SvClockDriftMetersPerSecond",
    "IsrbMeters", "IonosphericDelayMeters", "TroposphericDelayMeters", "WlsPositionXEcefMeters",
    "WlsPositionYEcefMeters", "WlsPositionZEcefMeters",
]
SENSORS = {"UncalAccel": 0, "UncalGyro": 1}
TRUTH = ["LatitudeDegrees", "LongitudeDegrees", "AltitudeMeters", "SpeedMps", "BearingDegrees"]


def convert(folder):
    """Saves the satellite data, the motion sensors and, in training trips, the ground truth."""
    out = os.path.join(config.WORK, "trips", "__".join(folder.split(os.sep)[-3:]))
    g = pd.read_csv(
        os.path.join(folder, "device_gnss.csv"),
        usecols=INTEGERS + FLOATS + ["SignalType"],
        low_memory=False,
        dtype={c: "Int64" for c in INTEGERS} | {"SignalType": "str"},
    )
    o = {c: g[c].fillna(-1).to_numpy(dtype=np.int64) for c in INTEGERS}
    o.update({c: pd.to_numeric(g[c], errors="coerce").to_numpy(dtype=np.float64) for c in FLOATS})
    index = {s: i for i, s in enumerate(SIGNALS)}
    o["sig"] = np.array([index.get(s, -1) for s in g["SignalType"].fillna("")], dtype=np.int64)
    np.savez(out + "__gnss.npz", **o)
    m = pd.read_csv(
        os.path.join(folder, "device_imu.csv"),
        usecols=["MessageType", "utcTimeMillis", "MeasurementX", "MeasurementY", "MeasurementZ"],
        low_memory=False,
    )
    m = m[m["MessageType"].isin(SENSORS.keys())]
    np.savez(
        out + "__imu.npz",
        type=m["MessageType"].map(SENSORS).to_numpy(dtype=np.int8),
        utc=m["utcTimeMillis"].to_numpy(dtype=np.int64),
        xyz=m[["MeasurementX", "MeasurementY", "MeasurementZ"]].to_numpy(dtype=np.float64),
    )
    truth = os.path.join(folder, "ground_truth.csv")
    if os.path.exists(truth):
        q = pd.read_csv(truth)
        np.savez(
            out + "__gt.npz",
            utc=q["UnixTimeMillis"].to_numpy(dtype=np.int64),
            **{c: pd.to_numeric(q[c], errors="coerce").to_numpy(dtype=np.float64) for c in TRUTH},
        )


def run():
    """Converts every trip, the largest ones first."""
    folders = [
        os.path.dirname(f)
        for f in glob.glob(os.path.join(config.DATA, "*", "*", "*", "device_gnss.csv"))
    ]
    if len(folders) != 196:
        raise SystemExit(f"{len(folders)} of 196 trips in {config.DATA}, unzip the dataset again")
    folders.sort(key=lambda d: -os.path.getsize(os.path.join(d, "device_imu.csv")))
    config.folder("trips")
    config.parallel(convert, folders)
