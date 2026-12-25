"""Folders and parallel execution, shared by every step."""

import os
from concurrent.futures import ProcessPoolExecutor

DATA = os.environ.get("GSDC_DATA", os.path.join("data", "sdc2023"))
WORK = os.environ.get("GSDC_WORK", "work")
JOBS = int(os.environ.get("GSDC_JOBS", "4"))


def folder(*parts):
    """Folder inside the work folder, created if it does not exist."""
    path = os.path.join(WORK, *parts)
    os.makedirs(path, exist_ok=True)
    return path


def parallel(function, items):
    """function(item) for every item, spread over several processes. The results keep the order."""
    with ProcessPoolExecutor(JOBS) as pool:
        return list(pool.map(function, items))
