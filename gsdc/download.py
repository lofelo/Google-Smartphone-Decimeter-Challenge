"""Step 2: downloads the public base station files (SOPAC) and satellite orbits (BKG)."""

import datetime
import json
import os
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor

from . import config

BASE = "http://garner.ucsd.edu/pub/rinex/{0:%Y}/{0:%j}/{1}"
ORBITS = (
    "https://igs.bkg.bund.de/root_ftp/IGS/BRDC/{0:%Y}/{0:%j}/BRDM00DLR_S_{0:%Y%j}0000_01D_MN.rnx.gz"
)
AGENT = {"User-Agent": "Mozilla/5.0 (compatible; gnss-research)"}


def stations():
    """Nearest base stations of each drive: day, name, distance (km), file and ECEF position."""
    with open(os.path.join(os.path.dirname(__file__), "base_stations.json")) as f:
        return json.load(f)


def orbit_file(day):
    """Local file with the satellite orbits of a day (yyyy-mm-dd)."""
    return os.path.join(config.WORK, "downloads", f"orbits_{day}.rnx.gz")


def fetch(job):
    """Downloads a file unless it is already there. job: url, path and smallest valid size."""
    url, path, smallest = job
    error = None
    if os.path.exists(path):
        return
    for wait in (0, 4, 8, 16, 32, 64):
        time.sleep(wait)
        try:
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=AGENT), timeout=120
            ) as f:
                data = f.read()
            if len(data) < smallest or data[:2] not in (b"\x1f\x8b", b"\x1f\x9d"):
                raise ValueError(f"unexpected content, {len(data)} bytes")
            with open(path + ".part", "wb") as f:
                f.write(data)
            os.replace(path + ".part", path)
            return
        except Exception as e:
            error = e
    raise RuntimeError(f"could not download {url} ({error})")


def run():
    """Two downloads at a time, so as not to overload the servers."""
    out = config.folder("downloads")
    jobs = {}
    for plan in stations().values():
        for s in plan:
            day = datetime.date.fromisoformat(s["day"])
            jobs[s["file"]] = BASE.format(day, s["file"]), os.path.join(out, s["file"]), 5e5
            jobs[s["day"]] = ORBITS.format(day), orbit_file(s["day"]), 3e5
    with ThreadPoolExecutor(2) as pool:
        for n, _ in enumerate(pool.map(fetch, [jobs[k] for k in sorted(jobs)]), 1):
            print(f"\r  {n} of {len(jobs)} files", end="", flush=True)
    print()
