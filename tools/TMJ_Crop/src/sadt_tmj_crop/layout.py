"""How a client should lay this tool's panel out. Presentation only.

Nothing here changes what `run()` accepts: `scripts/describe.py` merges these
hints into the published schema, and delete this file and the tool still works.

`scale_by` and `scale` are hidden because a clinician should not choose them. A
wrong value changes the size of the crop box with nothing on screen to show it,
and every crop of a study has to share one box to be comparable. They stay in
`run()` for research use through the API (reusing one patient's first time point
for the next, or normalising by mandible volume).

`keep_intermediate` is hidden for the reason AREG gives: what a reader wanted
from the raw step folders (the oriented scan, the mandible mask) comes back as
an Extra output, so the name means one thing.
"""

from . import catalogs

_ADVANCED = "Advanced"
# One slider per side, snapping to the multiples of 16 the box must be.
_SIZE = {"ui": "slider", "min": catalogs.BOX_MIN, "max": catalogs.BOX_MAX,
         "step": catalogs.BOX_STEP, "section": _ADVANCED}

LAYOUT = {
    "sides": {"label": "Joints to crop"},
    "outputs": {
        "label": catalogs.OUTPUT_LABEL,
        "note": catalogs.OUTPUT_NOTE,
        "option_help": dict(catalogs.OUTPUT_HELP),
    },
    # In Advanced: the default box is the one validated on a clinical cohort, and
    # a study compares crops of one size. The box keeps its centre at any size.
    "box_width": {**_SIZE, "label": "Crop width (voxels, left-right)"},
    "box_length": {**_SIZE, "label": "Crop length (voxels, front-back)"},
    "box_height": {**_SIZE, "label": "Crop height (voxels, up-down)"},
    "scale_by": {"hidden": True},
    "scale": {"hidden": True},
    "keep_intermediate": {"hidden": True, "label": "Raw intermediate files"},
}
