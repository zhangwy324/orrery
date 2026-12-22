"""Lab simulation: turns partial requests into complete jobs and advances the simulated lab in time.

This package's root is its public API: other boxes import it, never the modules under it.
Today it completes requests, with ``PresetResolver``, and runs one training job to its end in a
lab of its own, with ``run_job``. The lab itself is still a stand-in, the shared fake.
"""

from orrery.lab.resolver import PresetResolver
from orrery.lab.run import FIRST_RUN_ID, check_lab_directory, run_job

__all__ = ["FIRST_RUN_ID", "PresetResolver", "check_lab_directory", "run_job"]
