"""The patch drawn as a closed curve on the mesh, filled from a point inside it.

Upstream's `curve` type, without torch: the curve is sampled along each of its
segments, every vertex closer than `radius` to a sample is the outline, and the
outline is filled from the vertex nearest the middle point (see propagation).
"""

import logging

import numpy as np
from vtk.util.numpy_support import numpy_to_vtk, vtk_to_numpy

from .errors import ToolInputError
from .make_butterfly import within
from .propagation import Dilation

logger = logging.getLogger(__name__)

# A fill marking more of the mesh than this did not stay inside the curve.
MAX_FILLED_FRACTION = 0.5


def drawPatch(outlinePoints: list, polydata, mid, index: int):
    step = 0.2
    radius = 1.1
    # Consecutive samples must stay closer than the radius, or the outline has
    # holes the fill leaks through. Upstream's five steps per segment held for
    # the dense curves Slicer sends (segments under 5 mm, so exactly upstream's
    # samples) but not for a curve given by its corners.
    max_gap = 1.0
    P0 = np.asarray(outlinePoints, dtype=np.float32)
    P1 = np.roll(P0, -1, axis=0)
    # Upstream's torch.arange(0, 1 + step, step): 0, 0.2, ... 1.0.
    T5 = np.arange(0, 1 + step, step, dtype=np.float32)
    samples = []
    for a, b in zip(P0, P1):
        length = float(np.linalg.norm(b - a))
        steps = max(5, int(np.ceil(length / max_gap)))
        T = T5 if steps == 5 else np.linspace(0, 1, steps + 1, dtype=np.float32)
        samples.append((1 - T[:, None]) * a[None] + T[:, None] * b[None])
    P = np.concatenate(samples)

    V = vtk_to_numpy(polydata.GetPoints().GetData()).astype(np.float32)
    F = vtk_to_numpy(polydata.GetPolys().GetData()).reshape(-1, 4)[:, 1:].astype(np.int64)

    V_label = np.zeros(V.shape[0], dtype=np.float32)
    V_label[within(P, V, radius)] = 1

    mid = np.asarray(mid, dtype=np.float32).reshape(3)
    arg_midpoint_min = int(np.argmin(np.sum((V - mid) ** 2, axis=1)))
    V_label = Dilation(arg_midpoint_min, F, V_label, polydata)

    filled = float(np.mean(V_label == 1))
    if filled > MAX_FILLED_FRACTION:
        raise ToolInputError(
            "the curve fills {:.0%} of the surface: it is probably not closed "
            "around 'middle_point'. Close the curve and put the point inside "
            "it.".format(filled))

    V_labels_prediction = numpy_to_vtk(V_label, deep=True)
    V_labels_prediction.SetName(f'Butterfly{index}')

    polydata.GetPointData().AddArray(V_labels_prediction)
