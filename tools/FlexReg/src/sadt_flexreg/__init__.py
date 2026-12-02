"""FlexReg: build a registration patch on an intraoral surface, and register on it.

Ported from `FlexReg_CLI.py` and the `FlexReg_Method/` package of
SlicerAutomatedDentalTools. Two arches are aligned on a REGION the clinician
chooses rather than on the whole mesh, because teeth move between timepoints and
the palate does not: registering on everything drags the result toward whatever
moved most.

What upstream had that this does not, and why:

- `delete` renamed `Butterfly<n+1>` down over `Butterfly<n>` and dropped the
  last. It is array bookkeeping with no computation in it, and a round trip to
  a server costs more than doing it. It stays in the Slicer module.

`curve` is here as the `Curve` mode: the stroke is drawn in the 3D view, but
filling it is the same flood fill on the mesh as the butterfly patch's. The
panel sends the points of the curve, not the mesh it was drawn on.

No GPU and no torch: upstream's propagation called `.cuda()` with no
availability test, which is why the classic module shipped 191 lines of
`install_pytorch.py`. What it computes is a flood fill on the mesh, now done in
numpy (see `propagation`), vertex for vertex the same, on any machine.
"""

import logging
import os
from collections import Counter
from pathlib import Path
from typing import Literal

import json
import math

from . import progress
from .errors import ToolUnavailableError
from .pipeline import (
    BUTTERFLY_ARRAY,
    MUCOGINGIVAL_ARRAY,
    ToolInputError,
    apply_matrix,
    build_butterfly,
    draw_patch,
    merge_patches,
    read_surface,
    register,
    require_patch,
    surfaces_in,
    write_surface,
    write_transform,
)

logger = logging.getLogger(__name__)


# A curve drawn by hand in Slicer is a few hundred points; the cost of the fill
# grows with their number (8000 took 83 s on the server), so a request past this
# is refused before any of it is converted.
MAX_CURVE_POINTS = 2000
# The text itself, bounded before it is parsed: 2000 points written with full
# float precision stay far below this.
MAX_CURVE_CHARS = 200_000
# The outline is sampled every millimetre, so its length bounds the work as much
# as its point count does. A whole arch is about 150 mm around; a patch drawn on
# it is far shorter.
MAX_CURVE_LENGTH_MM = 1000.0


def _parse_curve(curve, middle_point):
    """The `Curve` mode's two inputs, read and checked before any surface is."""
    if isinstance(curve, str) and len(curve) > MAX_CURVE_CHARS:
        raise ToolInputError("'curve' is {} characters long, at most {} are accepted.".format(
            len(curve), MAX_CURVE_CHARS))
    try:
        points = json.loads(curve or "[]")
    except (TypeError, ValueError) as error:
        raise ToolInputError("'curve' is not a JSON list of [x, y, z] points ({}).".format(error))
    if not isinstance(points, list):
        raise ToolInputError("'curve' is not a JSON list of [x, y, z] points.")
    # Before any conversion: the length is what bounds the work below.
    if len(points) > MAX_CURVE_POINTS:
        raise ToolInputError("'curve' has {} points, at most {} are accepted.".format(
            len(points), MAX_CURVE_POINTS))
    try:
        outline = [[float(value) for value in point] for point in points]
    except (TypeError, ValueError) as error:
        raise ToolInputError("'curve' is not a JSON list of [x, y, z] points ({}).".format(error))
    if len(outline) < 3 or any(len(point) != 3 for point in outline):
        raise ToolInputError("'curve' needs at least three [x, y, z] points to close a patch.")
    if not all(math.isfinite(value) for point in outline for value in point):
        raise ToolInputError("'curve' holds a value that is not a finite number.")
    length = sum(math.dist(point, outline[i - 1]) for i, point in enumerate(outline))
    if length > MAX_CURVE_LENGTH_MM:
        raise ToolInputError("'curve' is {:.0f} mm long, at most {:.0f} mm are accepted.".format(
            length, MAX_CURVE_LENGTH_MM))
    try:
        middle = [float(value) for value in str(middle_point).split(",")]
    except ValueError:
        middle = []
    if len(middle) != 3:
        raise ToolInputError("'middle_point' is a point inside the curve, as \"x,y,z\".")
    if not all(math.isfinite(value) for value in middle):
        raise ToolInputError("'middle_point' holds a value that is not a finite number.")
    return outline, middle

# Above this RMS closest-point distance, in mm, a registration is flagged. The
# patch is chosen on tissue that does not move between timepoints, and an
# intraoral scanner resolves a surface to about 0.1 mm, so two scans of the same
# palate meet at a few tenths of a millimetre once aligned. A full millimetre
# means the two patches do not cover the same tissue -- different teeth chosen,
# a patch shifted on one side, two different arches -- or the ICP stopped in a
# local minimum. The result is still written: the threshold is a warning for
# whoever reads the log, not a verdict on the case.
RESIDUAL_WARNING_MM = 1.0


def run(
    surfaces: Path,
    output_dir: Path,
    mode: Literal["Patch", "Register", "Patch and register", "Curve"] = "Patch and register",
    patch: Literal["Palate (butterfly)", "Mucogingival line"] = "Palate (butterfly)",
    reference: Path = "",
    # ONE ROW PER CORNER, in the order a panel renders them: the tooth the
    # corner is placed along, then the position along it. Upstream put the two
    # side by side for the same reason -- a tooth number read three sections
    # away from the pad it drives says nothing about which corner it moves.
    #
    # Each position is ONE thing, not two settings: how far along its tooth the
    # boundary sits (0 at mid-arch, 1 on the tooth) and how far it moves fore or
    # aft in millimetres. Declared as a pair so the panel gives it a 2D pad whose
    # knob sits where the point sits on the arch. See layout.py for the axes.
    #
    # The tooth defaults are upstream's form defaults: the first molars and
    # canines of an upper arch.
    tooth_anterior_right: int = 6,
    anterior_right: tuple[float, float] = (0.5, 0.0),
    tooth_anterior_left: int = 11,
    anterior_left: tuple[float, float] = (0.5, 0.0),
    tooth_posterior_right: int = 3,
    posterior_right: tuple[float, float] = (0.5, 0.0),
    tooth_posterior_left: int = 14,
    posterior_left: tuple[float, float] = (0.5, 0.0),
    # The whole patch, moved rigidly: left-right and antero-posterior, in mm.
    shift: tuple[float, float] = (0.0, 0.0),
    output_suffix: str = "_Reg",
    # Which `Butterfly<n>` array a patch is written to. Upstream kept several
    # patches on one mesh, one array each, and registered on their union: a
    # second patch is index 2, and the first one stays.
    patch_index: int = 1,
    # The `Curve` mode: the closed curve drawn on the mesh, as a JSON list of
    # [x, y, z] points, and the point inside it the fill starts from, as
    # "x,y,z". Both in RAS, the frame Slicer shows the surface in.
    curve: str = "",
    middle_point: str = "",
    # A second surface the registration's transform is applied to, unchanged:
    # the lower arch, moved with the upper one it was scanned in occlusion with.
    also_move: Path = "",
) -> Path:
    """Build a registration patch on intraoral surfaces, and register them.

    Args:
        surfaces: One labelled intraoral surface (.vtk/.vtp/.stl), or a folder of
            them. A folder is one call rather than one call per patient.
        output_dir: Where the patched or registered surfaces are written.
        mode: Build the patch, register on a patch already there, both, or
            fill a curve drawn in Slicer into a patch (`Curve`).
        patch: Which region the registration is computed on. The palate is built
            from the four teeth below; the mucogingival line has to be present in
            the mesh already.
        reference: The surface the others are registered onto. Required to
            register, unused when only building a patch.
        tooth_anterior_right: Universal number of the anterior right tooth.
        anterior_right: Where that corner sits: ratio along the tooth (0 at
            mid-arch, 1 on the tooth) and millimetres fore or aft.
        tooth_anterior_left: Universal number of the anterior left tooth.
        anterior_left: Where that corner sits.
        tooth_posterior_right: Universal number of the posterior right tooth.
        posterior_right: Where that corner sits.
        tooth_posterior_left: Universal number of the posterior left tooth.
        posterior_left: Where that corner sits.
        shift: Millimetres the whole patch moves, left-right then fore-aft.
        output_suffix: Appended to each written file's name.
        patch_index: The patch built, as `Butterfly<patch_index>`; the others
            on the surface are kept and merged with it.
        curve: For `Curve`: the closed curve, a JSON list of [x, y, z] points.
        middle_point: For `Curve`: a point inside the curve, as "x,y,z".
        also_move: A surface moved by the same transform as the registered one
            (the opposing arch), written beside it with the same suffix.

    Returns:
        The output directory: the written surfaces, their `.tfm` transforms, and
        `FlexReg_report.json` naming per surface what was built and what it
        registered on.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    registering = mode in ("Register", "Patch and register")
    if patch_index < 1:
        raise ToolInputError("'patch_index' starts at 1, got {}.".format(patch_index))
    # The suffix is joined to file names under output_dir: a separator or '..'
    # would write outside it.
    if not output_suffix or "/" in output_suffix or "\\" in output_suffix \
            or ".." in output_suffix:
        raise ToolInputError(
            "'output_suffix' must be a non-empty name fragment, with no '/', '\\' or '..'.")
    outline = middle = None
    if mode == "Curve":
        outline, middle = _parse_curve(curve, middle_point)
    if str(also_move) and not registering:
        raise ToolInputError(
            "'also_move' is moved by a registration's transform: '{}' registers "
            "nothing.".format(mode))
    companion = None
    if str(also_move):
        companion = read_surface(str(also_move), argument="also_move")
    patch_array = BUTTERFLY_ARRAY if patch == "Palate (butterfly)" else MUCOGINGIVAL_ARRAY

    # Checked before a file is read: with no reference there is nothing to
    # register onto whatever the rest of the request says, and reading a cohort
    # first only delays the same answer.
    if registering and not str(reference):
        raise ToolInputError(
            "'{}' registers onto a reference surface: name one in 'reference'.".format(mode)
        )
    target = None
    if registering:
        target = read_surface(str(reference), argument="reference")
        # Checked once, before any surface is read: a reference with no patch
        # fails every surface of the batch the same way, and from inside the
        # engine it read "This tooth UR8 is not segmented" -- the patch label 1
        # taken for a tooth number -- with nothing saying which input it was.
        require_patch(target, patch_array, "'reference'")

    teeth = {
        "anterior_right": tooth_anterior_right,
        "anterior_left": tooth_anterior_left,
        "posterior_right": tooth_posterior_right,
        "posterior_left": tooth_posterior_left,
    }
    corners = {
        "anterior_right": anterior_right,
        "anterior_left": anterior_left,
        "posterior_right": posterior_right,
        "posterior_left": posterior_left,
    }
    ratios = {key: pair[0] for key, pair in corners.items()}
    adjustments = {key: pair[1] for key, pair in corners.items()}

    root = Path(surfaces)
    report = {"mode": mode, "patch": patch, "surfaces": {}}
    produced = []

    found = surfaces_in(str(root))
    total = len(found)
    # One companion with one output name: with several surfaces each would
    # rewrite it and only the last transform would be kept.
    if companion is not None and total > 1:
        raise ToolInputError(
            "'also_move' is one surface moved by one transform: it cannot go with "
            "{} surfaces. Run the surfaces one at a time.".format(total))
    failures = []
    for index, path in enumerate(found, start=1):
        # The counter, never the surface's name: a file name is patient
        # metadata and a progress message is stored and shown.
        progress.report(index, total, "surface")
        # Relative to the input root, so two patients named the same in
        # different folders do not overwrite each other and the output mirrors
        # the tree it came from.
        relative = os.path.relpath(path, str(root)) if root.is_dir() else os.path.basename(path)
        entry = {}
        step = "reading"
        try:
            surface = read_surface(path)

            if mode in ("Patch", "Patch and register") and patch == "Palate (butterfly)":
                step = "building the palate patch"
                build_butterfly(surface, teeth, ratios, adjustments, patch_index,
                                shift[0], shift[1])
                merge_patches(surface)
                entry["patch"] = BUTTERFLY_ARRAY

            if mode == "Curve":
                step = "filling the drawn curve"
                draw_patch(surface, outline, middle, patch_index)
                merge_patches(surface)
                entry["patch"] = BUTTERFLY_ARRAY

            destination = output_dir / relative
            destination.parent.mkdir(parents=True, exist_ok=True)
            stem = destination.stem
            written = destination.with_name(stem + output_suffix + destination.suffix)

            if registering:
                step = "registration"
                surface, matrix, residual = register(surface, target, patch_array)
                entry["registered_on"] = patch_array
                if residual is not None:
                    entry["residual_mm"] = round(residual, 3)
                    if residual > RESIDUAL_WARNING_MM:
                        logger.warning(
                            "surface %d of %d: ICP RMS residual %.2f mm, above %.1f mm: "
                            "the two '%s' patches may not cover the same tissue",
                            index, total, residual, RESIDUAL_WARNING_MM, patch_array,
                        )
                    else:
                        logger.info("surface %d of %d: ICP RMS residual %.2f mm",
                                    index, total, residual)
                step = "writing"
                transform_path = written.with_name(stem + output_suffix + ".tfm")
                write_transform(matrix, str(transform_path))
                entry["transform"] = str(transform_path)
                produced.append(str(transform_path))
                if companion is not None:
                    step = "moving 'also_move'"
                    moved = output_dir / (Path(str(also_move)).stem + output_suffix
                                          + Path(str(also_move)).suffix)
                    write_surface(apply_matrix(companion, matrix), str(moved))
                    entry["also_moved"] = str(moved)
                    produced.append(str(moved))

            step = "writing"
            write_surface(surface, str(written))
            entry["status"] = "ok"
            entry["output"] = str(written)
            produced.append(str(written))
        except ToolUnavailableError:
            # A deployment fault, identical for every surface: continuing would
            # only repeat it N times and bury it under a batch summary.
            raise
        except Exception as failed:
            # One patient the caller has to fix must not cost the other thirty-
            # nine: it is logged, reported, and the batch continues. The log
            # line is what an operator sees -- the job directory holding the
            # report is deleted when the run fails -- so it carries the
            # position, the step and the exception, never the file name.
            logger.warning("surface %d of %d: %s failed (%s: %s)",
                           index, total, step, type(failed).__name__, failed)
            entry = {"status": "failed", "step": step,
                     "error": "{}: {}".format(type(failed).__name__, failed)}
            failures.append(failed)
        report["surfaces"][relative] = entry

    processed = total - len(failures)
    report["summary"] = {"total": total, "processed": processed, "failed": len(failures)}
    # Written before the refusal below, for a caller running the tool locally.
    # On the server a failed run's job directory is deleted, so the refusal
    # itself carries the cause rather than pointing here.
    report_path = output_dir / "FlexReg_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    if not processed:
        causes = Counter("{}: {}".format(type(e).__name__, e) for e in failures)
        cause, count = causes.most_common(1)[0]
        message = "0 of {} surfaces processed; most common failure: {} ({} of {})".format(
            total, cause, count, total)
        # The caller's class only when every surface was refused for its
        # input; anything else is ours and must not read as a 422.
        if all(isinstance(e, ToolInputError) for e in failures):
            raise ToolInputError(message) from failures[0]
        raise RuntimeError(message) from failures[0]

    if failures:
        logger.warning("%d of %d surfaces processed, %d failed", processed, total, len(failures))
    else:
        logger.info("%d of %d surfaces processed, %d failed", processed, total, 0)

    return output_dir
