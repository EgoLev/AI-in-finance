# Earlier presentation export

This is a separate historical notebook from the local presentation export.
The [saved notebook](02_allocation_project.ipynb) preserves its original
executed outputs, and the [research log](RESEARCH_LOG.md) records the timing
comparison, performance-gap breakdown and direct Sharpe experiment. The
input snapshot and original weekly-return file were verified byte-for-byte
against the files already inherited from upstream. Embedded figures keep
the workbook self-contained for reading.

**Validation limitation.** The export selects 2011–2012 validation by
execution date, retaining a trade that exits on 7 January 2013 after the
first test decision on 4 January. This is the archived earlier version.
Its model-selection results should be read as exploratory and kept apart
from the corrected comparison in the [course research record](../../docs/COURSE_RESEARCH.md).
Open [the corrected foundation notebook](../../01_foundation.ipynb) for
the main teaching walkthrough.

For historical inspection, open the saved notebook without executing it.
Use the repository root as the working directory and the dependency file
`course/presentation_export/requirements.txt` for an archival rerun. The notebook's
opening instructions now state the same boundary limitation; only that markdown
was updated, without executing cells or changing saved code/results.
For a technical rerun of the archive, use a separate Python 3.12
environment with [the original pins](requirements.txt). Set the Jupyter
working directory to the repository root so the notebook can find the
shared data. The main course environment and lock are unchanged.
