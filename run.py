"""Computes the positions of the Kaggle competition smartphone-decimeter-2023."""

import argparse
import os

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--data", default="data/sdc2023", help="folder with the Kaggle dataset")
parser.add_argument("--work", default="work", help="folder for the intermediate files")
parser.add_argument(
    "--jobs",
    type=int,
    default=min(8, os.cpu_count() // 2 or 1),
    help="number of parallel processes",
)
parser.add_argument(
    "--validate", action="store_true", help="solve the training trips and show the error"
)

if __name__ == "__main__":
    args = parser.parse_args()
    if not os.path.exists(os.path.join(args.data, "sample_submission.csv")):
        parser.error(f"the dataset is not in {args.data}, see README.md")

    # Read by gsdc/config.py, also in the parallel processes. Each process uses a single thread
    os.environ["GSDC_DATA"] = os.path.abspath(args.data)
    os.environ["GSDC_WORK"] = os.path.abspath(args.work)
    os.environ["GSDC_JOBS"] = str(args.jobs)
    for library in ("OPENBLAS", "MKL", "OMP"):
        os.environ[f"{library}_NUM_THREADS"] = "1"

    from gsdc import pipeline

    pipeline.run("submission.csv", args.validate)
