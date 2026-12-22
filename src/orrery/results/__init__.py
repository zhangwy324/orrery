"""Results: metrics, experiment tracking, the model registry, analysis and reports.

This package's root is its public API: other boxes import it, never the modules under it.
"""

from orrery.results.report import render
from orrery.results.tracker import FileTracker, SavedRun, read_tracked_runs

__all__ = ["FileTracker", "SavedRun", "read_tracked_runs", "render"]
