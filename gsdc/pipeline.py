"""The whole process, from the dataset to submission.csv."""

import os
import pickle
import time

import numpy as np

from . import ambiguity, antenna, code_errors, config, convert, corrections, download
from . import float_solver, fusion, lane_map, submission
from .common import score, trips
from .observations import horizontal_error

# Phones with a carrier phase good enough to be used as a ruler
GOOD = (
    "pixel4", "pixel4xl", "pixel5", "pixel5a", "pixel6pro", "pixel7", "pixel7pro", "mi8",
    "xiaomimi8", "sm-g988b", "sm-s908b", "samsungs21ultra", "samsungs22ultra",
)

# Observations stored after the first solution, and those stored in single precision
FIELDS = (
    "K", "sig", "phone", "name", "utc", "gps", "toff", "sp", "sv", "el", "cn", "state", "Pc", "sP",
    "Lc", "Lok", "slip", "Dc", "Dr", "t",
)
SINGLE = "el", "cn", "Dc", "Dr", "sP", "sv"


def good(name):
    """True if the phone of a trip is in GOOD."""
    return name.split("__")[2] in GOOD


def double(r):
    """Copy of the stored observations, all of them in double precision."""
    return {k: x.astype(float) if k in SINGLE else x for k, x in r.items()}


def first_solution(name):
    """Satellites alone, then without the typical errors of the phone, then with the sensors."""
    r = float_solver.prepare(name)
    p, v = float_solver.solve(r, iters=16)
    p, v = float_solver.solve(r, p, iters=9, opt=dict(Lc=4.0, kP=1.0), v0=v, warm=True)
    a = fusion.solve(code_errors.remove(r, p, v), p, v, dict(imu=False, iters=9))
    q = code_errors.remove(r, a["p"], a["v"])
    o = {k: q[k].astype(np.float32) if k in SINGLE else q[k] for k in FIELDS}
    o["c"] = {"dts": q["c"]["dts"]}
    z = fusion.solve(double(o), a["p"], a["v"], dict(sD=2.0))
    with open(os.path.join(config.WORK, "first", name + ".pkl"), "wb") as f:
        pickle.dump((o, z), f)


def load_first(name):
    """Observations and first solution of a trip."""
    with open(os.path.join(config.WORK, "first", name + ".pkl"), "rb") as f:
        r, z = pickle.load(f)
    return double(r), z


def solve(job):
    """Final solution of a trip. job: name, output folder and solved trips that extend the map."""
    name, out, solved = job
    r, z = load_first(name)
    extra = [t for folder, cmin in solved for t in lane_map.solved_routes(folder, name, cmin)]
    M = lane_map.Map(name, z["p"], extra)
    if good(name):
        lanes = [lane_map.LanePrior(M)] if M.n else []
        if lanes:
            z = fusion.solve(r, z["p"], z["v"], dict(sD=2.0, prior=lanes), st=z)
        q = z["p"], z["v"], z["te"]
        ruler = ambiguity.FixPrior(
            float_solver.prepare(name), *q, lane_map.fix_prior(M, *q, ambiguity.OPT["T"])
        )
        z = fusion.solve(r, z["p"], z["v"], dict(sD=2.0, prior=[ruler] + lanes), st=z)
        conf = ruler.conf
    else:
        lanes = [lane_map.LanePrior(M, sl=0.30, Tl=5.0)] if M.n else []
        z = fusion.solve(r, z["p"], z["v"], dict(sD=2.0, sT=2.5, kT=1.5, prior=lanes), st=z)
        conf = np.zeros(len(z["p"]))
    np.savez(
        os.path.join(out, name + ".npz"),
        p=z["p"],
        te=z["te"],
        conf=conf,
        pu=fusion.at_utc(z),
        utc=r["utc"],
    )


def solve_test():
    """The good phones twice, the second time with their routes in the map, and then the rest."""
    first, second, rest = (config.folder("final", k) for k in ("first", "second", "rest"))
    names = trips("test")
    config.parallel(solve, [(n, first, ()) for n in names if good(n)])
    config.parallel(solve, [(n, second, ((first, 0.7),)) for n in names if good(n)])
    config.parallel(solve, [(n, rest, ((second, 0.0),)) for n in names if not good(n)])


def error(name):
    """Score of a training trip: average of the 50th and 95th percentiles of the error (m)."""
    with np.load(os.path.join(config.WORK, "final", "train", name + ".npz")) as z:
        p = z["pu"]
    return score(horizontal_error(float_solver.dense(name), p))


def solve_train():
    """Solves the training trips without their own ground truth and compares the result with it."""
    out = config.folder("final", "train")
    names = trips("train")
    config.parallel(solve, [(n, out, ()) for n in names])
    phones = {}
    for n, e in zip(names, config.parallel(error, names)):
        phones.setdefault(n.split("__")[2], []).append(e)
    print("\nphone            trips  error (m)")
    for p, e in sorted(phones.items(), key=lambda x: np.mean(x[1])):
        print(f"{p:16s} {len(e):5d}  {np.mean(e):9.2f}")
    print(f"{'all':16s} {len(names):5d}  {np.mean(sum(phones.values(), [])):9.3f}")


def step(name, function):
    """Runs a step, unless it was already finished in an earlier run."""
    mark = os.path.join(config.folder("done"), name.replace(" ", "_"))
    if os.path.exists(mark):
        print(f"{name}: already done")
        return
    start = time.time()
    print(f"{name}...", flush=True)
    function()
    print(f"  {time.time() - start:.0f} s", flush=True)
    open(mark, "w").close()


def run(output, validate=False):
    """Everything in order. validate: solves the training trips instead of the test ones."""
    for name, function in (
        ("Reading the dataset", convert.run),
        ("Downloading base stations and orbits", download.run),
        ("Base station corrections", corrections.run),
        ("Errors of each phone model", code_errors.run),
        ("Antenna of each phone model", antenna.run),
        ("Lane map", lane_map.run),
    ):
        step(name, function)
    step(
        "First solution", lambda: (config.folder("first"), config.parallel(first_solution, trips()))
    )
    if validate:
        solve_train()
        return
    step("Final solution", solve_test)
    submission.write(output)
    print(f"Written {output}")
