"""Accurate route of a car from the satellite signals and motion sensors of a phone inside it."""

import warnings

# Seconds and satellites without data are normal, but numpy warns about them
warnings.filterwarnings("ignore", "All-NaN|Mean of empty", RuntimeWarning)
