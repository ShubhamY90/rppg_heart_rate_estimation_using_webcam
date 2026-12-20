"""
scripts/forehead_and_cheeks.py
==============================
Live demo of the forehead + cheek ROI extraction.

The ROI module itself is imported by the main pipeline, so it now lives in
src/rppg/forehead_and_cheeks.py. This script just runs that module's demo:

    python scripts/forehead_and_cheeks.py      (press Q to quit)
"""

import os
import runpy

ROI_MODULE = os.path.join(
    os.path.dirname(os.path.abspath(__file__)),
    "..", "src", "rppg", "forehead_and_cheeks.py",
)

if __name__ == "__main__":
    runpy.run_path(os.path.abspath(ROI_MODULE), run_name="__main__")
