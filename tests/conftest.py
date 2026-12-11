import os

# Headless plotting: tests and experiment scripts must not open Tk windows.
os.environ.setdefault("MPLBACKEND", "Agg")
