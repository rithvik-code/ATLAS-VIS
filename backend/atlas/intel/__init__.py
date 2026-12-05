"""Read-only intelligence over the memory database.

Everything in this package is computed from rows that actually exist in SQLite
(observations, events, relations, hypotheses, enrollments). There are no canned
results: when the memory is empty the reports say so.
"""

from atlas.intel.analytics import (
    explain_object,
    reconstruct_layout,
    scene_report,
    visual_search,
)

__all__ = ["explain_object", "reconstruct_layout", "scene_report", "visual_search"]
