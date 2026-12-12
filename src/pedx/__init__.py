"""PedX — real-time pedestrian detection in dense crowds.

A comparative benchmark of one-stage, two-stage and transformer detectors, plus the
real-time system built from the winning configuration.

Research question
-----------------
How do modern detectors trade accuracy against real-time throughput for pedestrian detection
in dense, heavily-occluded crowd scenes, and can crowd-aware non-maximum suppression recover
the recall that greedy NMS destroys when bodies overlap?

Entry points
------------
- :mod:`pedx.cli` — the ``pedx`` command line
- :mod:`pedx.models` — detectors behind one interface
- :mod:`pedx.eval` — MR^-2, COCO AP, Jaccard Index, latency
- :mod:`pedx.nms` — the suppression variants under study
- :mod:`pedx.rt` — the real-time pipeline
"""

__version__ = "0.1.0"

__all__ = ["__version__"]
