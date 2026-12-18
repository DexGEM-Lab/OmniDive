"""Importable Demo 3 physical checker, shared with the installed facade.

The packaged implementation is the single source of geometry and thresholds;
this module keeps the demo API usable without making the facade depend on an
unpackaged demos directory. All checks are pure, with no HTTP or file access.
"""
from skydive.dexathlon.physical_check import check_goal, score_objects

__all__ = ["check_goal", "score_objects"]
