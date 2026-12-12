"""Human-in-the-loop labelling: fix vision tracks, override fields, save verified corners.

Pure-Python logic lives in `setpiece.labeling.store` (testable, no streamlit); the UI is
`apps/labeler.py`.
"""

from setpiece.labeling.store import (
    DataPaths,
    EditLog,
    LabelSession,
    Overrides,
    apply_edit,
    apply_edits,
    progress,
    progress_summary,
)

__all__ = [
    "DataPaths",
    "EditLog",
    "LabelSession",
    "Overrides",
    "apply_edit",
    "apply_edits",
    "progress",
    "progress_summary",
]
