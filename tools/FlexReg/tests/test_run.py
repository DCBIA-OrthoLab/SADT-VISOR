"""FlexReg's unit tests: no GPU, no weights, no network.

The patch is built in numpy on the CPU, so it runs here too. Everything --
reading, the coordinate convention, discovery, the argument rules, the patch,
the report -- runs for real against synthetic surfaces.
"""

import json
import os
from pathlib import Path

import numpy as np
import pytest
import vtk
from vtk.util.numpy_support import numpy_to_vtk

import sadt_flexreg
from sadt_flexreg import pipeline
from sadt_flexreg.pipeline import ToolInputError


def _write_surface(path, labelled=True, points=None):
    """A minimal polydata, optionally carrying a per-point label array."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    coordinates = points if points is not None else (
        (0, 0, 0), (1, 0, 0), (0, 1, 0), (1, 1, 1),
    )
    vtk_points = vtk.vtkPoints()
    for coordinate in coordinates:
        vtk_points.InsertNextPoint(*coordinate)

    polys = vtk.vtkCellArray()
    for triangle in ((0, 1, 2), (0, 1, 3), (1, 2, 3), (0, 2, 3)):
        polys.InsertNextCell(3)
        for point_id in triangle:
            polys.InsertCellPoint(point_id)

    surface = vtk.vtkPolyData()
    surface.SetPoints(vtk_points)
    surface.SetPolys(polys)

    if labelled:
        labels = numpy_to_vtk(np.arange(len(coordinates), dtype=np.int32), deep=True)
        labels.SetName("Universal_ID")
        surface.GetPointData().AddArray(labels)

    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetFileTypeToBinary()
    writer.SetInputData(surface)
    writer.Write()
    return str(path)


# ---------------------------------------------------------------------------
# The coordinate convention


def test_a_surface_leaves_in_the_convention_it_arrived_in(tmp_path):
    """Upstream flipped LPS to RAS on read and never flipped back, so the file
    it wrote was RAS. Invisible while both ends are Slicer, wrong the moment
    anything else reads the result."""
    source = _write_surface(tmp_path / "in.vtk", points=((3.0, 5.0, 7.0),) * 4)

    surface = pipeline.read_surface(source)
    written = pipeline.write_surface(surface, str(tmp_path / "out.vtk"))

    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(written)
    reader.Update()
    assert reader.GetOutput().GetPoint(0) == pytest.approx((3.0, 5.0, 7.0))


def test_reading_converts_to_ras(tmp_path):
    """The engines work in RAS, which is the flip's whole purpose."""
    source = _write_surface(tmp_path / "in.vtk", points=((3.0, 5.0, 7.0),) * 4)

    surface = pipeline.read_surface(source)

    assert surface.GetPoint(0) == pytest.approx((-3.0, -5.0, 7.0))


# ---------------------------------------------------------------------------
# What it reads


def test_a_stl_is_read_rather_than_silently_empty(tmp_path):
    """Upstream used vtkPolyDataReader for everything, so a .stl came back as an
    empty mesh and failed much later without naming the file."""
    surface = vtk.vtkSphereSource()
    surface.Update()
    path = tmp_path / "arch.stl"
    writer = vtk.vtkSTLWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(surface.GetOutput())
    writer.Write()

    assert pipeline.read_surface(str(path)).GetNumberOfPoints() > 0


def test_a_file_that_is_not_a_surface_is_refused_by_name(tmp_path):
    path = tmp_path / "scan.nii.gz"
    path.write_bytes(b"not a surface")

    with pytest.raises(ToolInputError, match="is not a surface"):
        pipeline.read_surface(str(path))


def test_a_folder_is_walked_and_sorted(tmp_path):
    """A cohort is one call: the server pays a process start-up per call, and
    sorted because readdir order varies between filesystems."""
    _write_surface(tmp_path / "b" / "second.vtk")
    _write_surface(tmp_path / "a" / "first.vtk")

    found = pipeline.surfaces_in(str(tmp_path))

    assert [os.path.basename(path) for path in found] == ["first.vtk", "second.vtk"]


def test_a_folder_with_no_surface_says_what_it_wanted(tmp_path):
    (tmp_path / "notes.txt").write_text("nothing here")

    with pytest.raises(ToolInputError, match=r"\.vtk"):
        pipeline.surfaces_in(str(tmp_path))


# ---------------------------------------------------------------------------
# The argument rules


def test_registering_without_a_reference_is_refused_before_anything_is_read(tmp_path):
    """Reading a cohort first only delays the same answer."""
    with pytest.raises(ToolInputError, match="reference"):
        sadt_flexreg.run(
            surfaces=tmp_path / "absent",
            output_dir=tmp_path / "out",
            mode="Register",
        )


def test_registering_on_a_patch_that_is_not_there_says_so(tmp_path):
    """A mesh with no patch array has nothing to register on, and an ICP run on
    an empty selection is the failure this replaces."""
    plain = pipeline.read_surface(_write_surface(tmp_path / "plain.vtk"))

    with pytest.raises(ToolInputError, match="Butterfly"):
        pipeline.register(plain, plain, pipeline.BUTTERFLY_ARRAY)


# ---------------------------------------------------------------------------
# The transform


def test_the_written_transform_maps_registered_back_onto_the_original(tmp_path):
    """Direction asserted rather than assumed: a Slicer transform node maps the
    space, not the points, so getting it backwards is silent."""
    import SimpleITK as sitk

    matrix = np.eye(4)
    matrix[:3, 3] = (10.0, 0.0, 0.0)
    path = pipeline.write_transform(matrix, str(tmp_path / "t.tfm"))

    transform = sitk.ReadTransform(path)
    parameters = np.asarray(transform.GetParameters())
    # LPS: the flip negates x, and the transform is the inverse of the applied
    # one, so a +10 mm move in RAS is a +10 mm translation here.
    assert parameters[9] == pytest.approx(10.0)


def test_an_identity_registration_writes_an_identity_transform(tmp_path):
    import SimpleITK as sitk

    path = pipeline.write_transform(np.eye(4), str(tmp_path / "t.tfm"))

    parameters = np.asarray(sitk.ReadTransform(path).GetParameters())
    assert parameters[:9] == pytest.approx(np.eye(3).flatten())
    assert parameters[9:] == pytest.approx((0.0, 0.0, 0.0))


# ---------------------------------------------------------------------------
# Merging patches


def test_several_drawn_patches_merge_into_the_one_the_registration_reads(tmp_path):
    """A mesh can carry Butterfly1..N; the registration reads `Butterfly`."""
    surface = pipeline.read_surface(_write_surface(tmp_path / "in.vtk"))
    for index, values in ((1, [1, 0, 0, 0]), (2, [0, 0, 1, 0])):
        array = numpy_to_vtk(np.array(values, dtype=np.int32), deep=True)
        array.SetName("Butterfly{}".format(index))
        surface.GetPointData().AddArray(array)

    pipeline.merge_patches(surface)

    from vtk.util.numpy_support import vtk_to_numpy
    merged = vtk_to_numpy(surface.GetPointData().GetArray(pipeline.BUTTERFLY_ARRAY))
    assert merged.tolist() == [1, 0, 1, 0]


def test_a_mesh_with_no_patch_is_left_alone(tmp_path):
    surface = pipeline.read_surface(_write_surface(tmp_path / "in.vtk"))

    pipeline.merge_patches(surface)

    assert not surface.GetPointData().HasArray(pipeline.BUTTERFLY_ARRAY)


# ---------------------------------------------------------------------------
# ApplyTransform, whose branches were undefined names


def test_applying_a_transform_to_something_that_is_not_a_surface_is_named(tmp_path):
    """Upstream dispatched on type and called `TransformDict`/`TransformList`,
    neither of which exists in this module: the file was copied from AREG_IOS
    without them, so both branches raised NameError on a path only a real run
    reaches. Refused by name now, rather than returning the input unchanged --
    which would be a registration that quietly did nothing."""
    from sadt_flexreg.transformation import ApplyTransform

    with pytest.raises(TypeError, match="vtkPolyData"):
        ApplyTransform({"a": 1}, np.eye(4))


# ---------------------------------------------------------------------------
# The batch


def test_one_unusable_surface_does_not_cost_the_others(tmp_path):
    """Reported per surface and the batch continues: one patient a caller has to
    fix must not lose the other thirty-nine."""
    _write_surface(tmp_path / "good.vtk")
    (tmp_path / "bad.vtk").write_bytes(b"truncated")

    sadt_flexreg.run(surfaces=tmp_path, output_dir=tmp_path / "out", mode="Patch",
                     patch="Mucogingival line")

    report = json.loads((tmp_path / "out" / "FlexReg_report.json").read_text())
    assert report["summary"]["total"] == 2
    assert report["summary"]["failed"] == 1
    assert report["summary"]["processed"] == 1


def test_a_batch_where_nothing_worked_raises_rather_than_reporting_success(tmp_path):
    (tmp_path / "bad.vtk").write_bytes(b"truncated")

    with pytest.raises(ToolInputError, match="0 of 1 surfaces processed"):
        sadt_flexreg.run(surfaces=tmp_path, output_dir=tmp_path / "out", mode="Patch")


def test_the_output_mirrors_the_input_tree(tmp_path):
    """Keyed by path relative to the input root, so two patients named the same
    in different folders do not overwrite each other."""
    _write_surface(tmp_path / "p1" / "arch.vtk")
    _write_surface(tmp_path / "p2" / "arch.vtk")

    sadt_flexreg.run(surfaces=tmp_path, output_dir=tmp_path / "out", mode="Patch",
                     patch="Mucogingival line")

    assert (tmp_path / "out" / "p1" / "arch_Reg.vtk").is_file()
    assert (tmp_path / "out" / "p2" / "arch_Reg.vtk").is_file()


# ---------------------------------------------------------------------------
# The corner pairs


def test_a_corner_is_one_position_rather_than_two_settings(tmp_path):
    """Each pair reaches the engine as (ratio, adjust), in that order.

    Upstream had ten flat floats read off a Qt form. They are five pairs here so
    the panel gives each corner a 2D pad whose knob sits where the point sits on
    the arch; getting the order backwards would move a corner sideways when the
    clinician pushed it forward, which nothing downstream could detect.
    """
    seen = {}

    def _capture(surface, teeth, ratios, adjustments, index, shift_lr, shift_ap):
        seen.update(ratios=dict(ratios), adjustments=dict(adjustments),
                    shift=(shift_lr, shift_ap))
        return surface

    import sadt_flexreg as tool
    original = tool.build_butterfly
    tool.build_butterfly = _capture
    try:
        _write_surface(tmp_path / "arch.vtk")
        tool.run(
            surfaces=tmp_path / "arch.vtk",
            output_dir=tmp_path / "out",
            mode="Patch",
            anterior_right=(0.8, -2.0),
            shift=(3.0, -4.0),
        )
    finally:
        tool.build_butterfly = original

    assert seen["ratios"]["anterior_right"] == 0.8
    assert seen["adjustments"]["anterior_right"] == -2.0
    assert seen["shift"] == (3.0, -4.0)


def test_every_corner_keeps_its_own_pair(tmp_path):
    """Four pads, four corners: a transposition here would be invisible in a
    report and visible only as a misplaced patch."""
    seen = {}

    def _capture(surface, teeth, ratios, adjustments, index, shift_lr, shift_ap):
        seen.update(ratios=dict(ratios), adjustments=dict(adjustments))
        return surface

    import sadt_flexreg as tool
    original = tool.build_butterfly
    tool.build_butterfly = _capture
    try:
        _write_surface(tmp_path / "arch.vtk")
        tool.run(
            surfaces=tmp_path / "arch.vtk", output_dir=tmp_path / "out", mode="Patch",
            anterior_right=(0.1, 1.0), anterior_left=(0.2, 2.0),
            posterior_right=(0.3, 3.0), posterior_left=(0.4, 4.0),
        )
    finally:
        tool.build_butterfly = original

    assert seen["ratios"] == {
        "anterior_right": 0.1, "anterior_left": 0.2,
        "posterior_right": 0.3, "posterior_left": 0.4,
    }
    assert seen["adjustments"] == {
        "anterior_right": 1.0, "anterior_left": 2.0,
        "posterior_right": 3.0, "posterior_left": 4.0,
    }


def test_a_tooth_the_arch_does_not_have_fails_the_surface(tmp_path, monkeypatch):
    """Upstream logged `ToothNoExist` and returned.

    A lower arch has none of the palate teeth, so every run on one wrote the
    mesh back with no Butterfly array and reported "1 processed, 0 failed" --
    a success with nothing in it. Found by running the lower arch test file.
    """
    from sadt_flexreg import make_butterfly
    from sadt_flexreg.util import ToothNoExist

    def _missing(**_kwargs):
        raise ToothNoExist("UR6")

    monkeypatch.setattr(make_butterfly, "butterflyPatch", _missing)
    _write_surface(tmp_path / "lower.vtk")

    with pytest.raises(ToolInputError, match="UR6"):
        sadt_flexreg.run(surfaces=tmp_path / "lower.vtk",
                         output_dir=tmp_path / "out", mode="Patch")

    report = json.loads((tmp_path / "out" / "FlexReg_report.json").read_text())
    assert report["summary"] == {"total": 1, "processed": 0, "failed": 1}


def test_a_run_where_nothing_worked_still_writes_its_report(tmp_path):
    """A local caller still gets the per-surface reasons. The refusal itself
    must not point at the report: on the server a failed run's directory is
    deleted, so it carries the cause instead."""
    (tmp_path / "bad.vtk").write_bytes(b"truncated")

    with pytest.raises(ToolInputError, match="most common failure: ToolInputError") as refused:
        sadt_flexreg.run(surfaces=tmp_path, output_dir=tmp_path / "out", mode="Patch")

    assert (tmp_path / "out" / "FlexReg_report.json").is_file()
    assert "report" not in str(refused.value)


def test_a_batch_says_which_surface_it_is_on(tmp_path, monkeypatch):
    """One event per surface, rising, and the position rather than the name.

    Two patients here are both called `arch.vtk`, which is exactly why the
    message carries the counter: the name identifies neither the patient nor
    the position, and it is patient metadata besides.
    """
    events_file = tmp_path / "events.jsonl"
    monkeypatch.setenv("SADT_PROGRESS_FILE", str(events_file))
    _write_surface(tmp_path / "in" / "p1" / "arch.vtk")
    _write_surface(tmp_path / "in" / "p2" / "arch.vtk")

    sadt_flexreg.run(surfaces=tmp_path / "in", output_dir=tmp_path / "out",
                     mode="Patch", patch="Mucogingival line")

    events = [json.loads(line) for line in events_file.read_text().splitlines() if line]
    assert [e["message"] for e in events] == ["surface 1 of 2", "surface 2 of 2"]
    assert [e["fraction"] for e in events] == [0.0, 0.5]


# ---------------------------------------------------------------------------
# What an operator sees


def _patched(path, values=None):
    """A labelled surface also carrying a `Butterfly` patch array."""
    reader = vtk.vtkPolyDataReader()
    reader.SetFileName(_write_surface(path))
    reader.Update()
    surface = reader.GetOutput()
    array = numpy_to_vtk(np.array(values or [1, 1, 1, 1], dtype=np.int32), deep=True)
    array.SetName(pipeline.BUTTERFLY_ARRAY)
    surface.GetPointData().AddArray(array)
    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(surface)
    writer.Write()
    return str(path)


def test_every_flexreg_logger_reaches_the_package_logger():
    """Upstream gave each module its own logger name ("FlexReg_ICP", ...) with
    propagate off and a stdout handler, so not one line reached the server,
    which collects records under the package's name only."""
    import importlib
    import logging
    import pkgutil

    for module in pkgutil.iter_modules(sadt_flexreg.__path__):
        importlib.import_module("sadt_flexreg." + module.name)

    names = [name for name in logging.root.manager.loggerDict
             if name.startswith("sadt_flexreg") or name.startswith("FlexReg")]
    assert "sadt_flexreg.ICP" in names
    for name in names:
        logger = logging.getLogger(name)
        assert name.startswith("sadt_flexreg"), name
        assert logger.propagate, name
        assert not logger.handlers, name


def test_a_failed_surface_is_logged_by_position_class_and_reason(tmp_path, caplog):
    _write_surface(tmp_path / "a_good.vtk")
    (tmp_path / "b_bad.vtk").write_bytes(b"truncated")

    with caplog.at_level("INFO", logger="sadt_flexreg"):
        sadt_flexreg.run(surfaces=tmp_path, output_dir=tmp_path / "out", mode="Patch",
                         patch="Mucogingival line")

    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any(m.startswith("surface 2 of 2: reading failed (ToolInputError: ")
               and "holds no surface points" in m for m in warnings), warnings
    assert "1 of 2 surfaces processed, 1 failed" in warnings
    assert not any("b_bad" in m for m in warnings)


def test_a_batch_where_nothing_worked_for_a_server_fault_is_not_a_caller_error(
        tmp_path, monkeypatch):
    """Only an input refusal is the caller's to fix; anything else must not be
    answered with a 422."""
    def _broken(path, argument=None):
        raise OSError("disk unreadable")

    monkeypatch.setattr(sadt_flexreg, "read_surface", _broken)
    _write_surface(tmp_path / "in" / "arch.vtk")

    with pytest.raises(RuntimeError, match=r"0 of 1 surfaces processed; most common failure: "
                                           r"OSError: disk unreadable \(1 of 1\)") as raised:
        sadt_flexreg.run(surfaces=tmp_path / "in", output_dir=tmp_path / "out",
                         mode="Patch", patch="Mucogingival line")
    assert not isinstance(raised.value, ValueError)


def test_a_missing_reference_is_named_by_its_argument(tmp_path):
    with pytest.raises(ToolInputError, match="^'reference' path does not exist"):
        sadt_flexreg.run(surfaces=tmp_path / "absent", output_dir=tmp_path / "out",
                         mode="Register", reference=tmp_path / "nowhere.vtk")


def test_a_reference_without_the_patch_is_refused_before_the_batch(tmp_path):
    """From inside the engine this read "This tooth UR8 is not segmented" -- the
    patch label 1 taken for a tooth number -- naming neither the input nor the
    patch. `surfaces` does not exist here: the refusal comes first."""
    reference = _write_surface(tmp_path / "ref.vtk")

    with pytest.raises(ToolInputError, match="^'reference' carries no 'Butterfly' patch array"):
        sadt_flexreg.run(surfaces=tmp_path / "absent", output_dir=tmp_path / "out",
                         mode="Register", reference=reference)


def test_a_reference_whose_patch_marks_nothing_is_refused(tmp_path):
    reference = _patched(tmp_path / "ref.vtk", values=[0, 0, 0, 0])

    with pytest.raises(ToolInputError, match="'reference''s 'Butterfly' patch array marks no point"):
        sadt_flexreg.run(surfaces=tmp_path / "absent", output_dir=tmp_path / "out",
                         mode="Register", reference=reference)


def test_an_unsegmented_surface_is_named_as_such(tmp_path, caplog):
    """The engine said "This surf doesnt have this property Universal_ID"."""
    _write_surface(tmp_path / "in" / "arch.vtk", labelled=False)

    with caplog.at_level("WARNING", logger="sadt_flexreg"):
        with pytest.raises(ToolInputError, match="no 'Universal_ID' labels"):
            sadt_flexreg.run(surfaces=tmp_path / "in", output_dir=tmp_path / "out", mode="Patch")

    assert any(r.getMessage().startswith("surface 1 of 1: building the palate patch failed")
               for r in caplog.records)


def test_a_registration_logs_its_residual(tmp_path, caplog):
    reference = _patched(tmp_path / "ref.vtk")
    _patched(tmp_path / "in" / "arch.vtk")

    with caplog.at_level("INFO", logger="sadt_flexreg"):
        sadt_flexreg.run(surfaces=tmp_path / "in", output_dir=tmp_path / "out",
                         mode="Register", reference=reference)

    messages = [r.getMessage() for r in caplog.records]
    assert any(m.startswith("surface 1 of 1: ICP RMS residual 0.00 mm") for m in messages), messages
    report = json.loads((tmp_path / "out" / "FlexReg_report.json").read_text())
    assert report["surfaces"]["arch.vtk"]["residual_mm"] == pytest.approx(0.0, abs=1e-3)


def test_a_large_residual_is_a_warning(tmp_path, caplog, monkeypatch):
    reference = _patched(tmp_path / "ref.vtk")
    _patched(tmp_path / "in" / "arch.vtk")
    monkeypatch.setattr(sadt_flexreg, "register",
                        lambda surface, target, array: (surface, np.eye(4), 2.5))

    with caplog.at_level("INFO", logger="sadt_flexreg"):
        sadt_flexreg.run(surfaces=tmp_path / "in", output_dir=tmp_path / "out",
                         mode="Register", reference=reference)

    warnings = [r.getMessage() for r in caplog.records if r.levelname == "WARNING"]
    assert any(m.startswith("surface 1 of 1: ICP RMS residual 2.50 mm, above 1.0 mm")
               for m in warnings), warnings


def test_the_propagation_needs_no_torch():
    """The patch is built on any machine, a Mac included: no torch, no GPU."""
    import sys
    from sadt_flexreg import draw, make_butterfly, propagation  # noqa: F401

    assert "torch" not in sys.modules


def test_a_real_run_never_imports_torch(tmp_path):
    """A fresh interpreter draws a patch and registers it: torch stays out.

    In-process, another test may already have imported it; and an import deep
    in the registration would not show at package import.
    """
    import subprocess
    import sys

    fixed = tmp_path / "fixed.vtk"
    moving = tmp_path / "moving.vtk"
    for path in (fixed, moving):
        _grid(path)
    script = (
        "import sys, json\n"
        "import sadt_flexreg\n"
        "corners = [(5, 5), (15, 5), (15, 15), (5, 15)]\n"
        "curve = json.dumps([[-x, -y, 0.0] for x, y in corners])\n"
        "out = sys.argv[3]\n"
        "sadt_flexreg.run(surfaces=sys.argv[1], output_dir=out + '/a', mode='Curve',\n"
        "                 curve=curve, middle_point='-10,-10,0')\n"
        "sadt_flexreg.run(surfaces=sys.argv[2], output_dir=out + '/b', mode='Curve',\n"
        "                 curve=curve, middle_point='-10,-10,0')\n"
        "sadt_flexreg.run(surfaces=out + '/b/moving_Reg.vtk', output_dir=out + '/c',\n"
        "                 mode='Register', reference=out + '/a/fixed_Reg.vtk')\n"
        "assert not [m for m in sys.modules if m == 'torch' or m.startswith('torch.')], 'torch imported'\n"
    )
    result = subprocess.run(
        [sys.executable, "-c", script, str(fixed), str(moving), str(tmp_path / "o")],
        capture_output=True, text=True)
    assert result.returncode == 0, result.stderr[-2000:]


def test_the_fill_stops_at_the_outline():
    """A strip of six vertices, the outline on the fourth: the seed's side fills,
    the far side stays empty, the outline stays labelled."""
    import numpy as np
    from sadt_flexreg.propagation import Dilation

    # 0-1-2-3-4-5 as a ribbon of triangles over two rows (top i, bottom i+6).
    F = []
    for i in range(5):
        F += [[i, i + 1, i + 6], [i + 1, i + 7, i + 6]]
    texture = np.zeros(12, dtype=np.float32)
    texture[[3, 9]] = 1
    labels = Dilation(0, np.array(F), texture)
    assert labels[[0, 1, 2, 3, 6, 7, 8, 9]].min() == 1
    assert labels[[4, 5, 10, 11]].max() == 0


# ---------------------------------------------------------------------------
# What the Slicer panel needs to match upstream's module: an index per patch,
# the patch drawn as a curve, and the opposing arch moved with the registered one


def test_a_patch_index_below_one_is_refused(tmp_path):
    with pytest.raises(ToolInputError, match="patch_index"):
        sadt_flexreg.run(surfaces=tmp_path / "absent", output_dir=tmp_path / "out",
                         mode="Patch", patch_index=0)


@pytest.mark.parametrize("curve, middle, says", [
    ("", "0,0,0", "three"),
    ("[[0, 0, 0], [1, 0, 0]]", "0,0,0", "three"),
    ("not json", "0,0,0", "JSON"),
    ("[[0, 0, 0], [1, 0, 0], [0, 1, 0]]", "", "middle_point"),
    ("[[0, 0, 0], [1, 0, 0], [0, 1]]", "0,0,0", "three"),
])
def test_a_curve_that_cannot_close_a_patch_is_refused_before_anything_is_read(
        tmp_path, curve, middle, says):
    with pytest.raises(ToolInputError, match=says):
        sadt_flexreg.run(surfaces=tmp_path / "absent", output_dir=tmp_path / "out",
                         mode="Curve", curve=curve, middle_point=middle)


def test_also_move_is_refused_when_nothing_is_registered(tmp_path):
    with pytest.raises(ToolInputError, match="also_move"):
        sadt_flexreg.run(surfaces=tmp_path / "absent", output_dir=tmp_path / "out",
                         mode="Patch", also_move=tmp_path / "lower.vtk")


def test_apply_matrix_moves_every_point(tmp_path):
    surface = pipeline.read_surface(_write_surface(tmp_path / "in.vtk"))
    matrix = np.eye(4)
    matrix[:3, 3] = (1.0, 2.0, 3.0)

    moved = pipeline.apply_matrix(surface, matrix)

    from vtk.util.numpy_support import vtk_to_numpy
    before = vtk_to_numpy(surface.GetPoints().GetData())
    after = vtk_to_numpy(moved.GetPoints().GetData())
    assert after - before == pytest.approx(np.tile((1.0, 2.0, 3.0), (len(before), 1)))


def test_the_opposing_arch_is_moved_by_the_registration_transform(tmp_path, monkeypatch):
    """Upstream's `lower_arch`: the same matrix, the same suffix, the same folder."""
    from vtk.util.numpy_support import vtk_to_numpy

    def labelled(path):
        written = _write_surface(path)
        surface = pipeline.read_surface(written)
        array = numpy_to_vtk(np.ones(4, dtype=np.int32), deep=True)
        array.SetName(pipeline.BUTTERFLY_ARRAY)
        surface.GetPointData().AddArray(array)
        pipeline.write_surface(surface, written)
        return written

    moving = labelled(tmp_path / "T2_U.vtk")
    fixed = labelled(tmp_path / "T1_U.vtk")
    lower = _write_surface(tmp_path / "T2_L.vtk")

    shift = np.eye(4)
    shift[:3, 3] = (5.0, 0.0, 0.0)
    monkeypatch.setattr(sadt_flexreg, "register",
                        lambda source, target, patch: (pipeline.apply_matrix(source, shift),
                                                       shift, 0.0))

    out = sadt_flexreg.run(surfaces=moving, output_dir=tmp_path / "out", mode="Register",
                           reference=fixed, also_move=lower, output_suffix="_Reg")

    moved = out / "T2_L_Reg.vtk"
    assert moved.is_file()
    original = vtk_to_numpy(pipeline.read_surface(lower).GetPoints().GetData())
    result = vtk_to_numpy(pipeline.read_surface(str(moved)).GetPoints().GetData())
    # Both read back in RAS, where the shift was applied.
    assert result - original == pytest.approx(np.tile((5.0, 0.0, 0.0), (4, 1)))
    report = json.loads((out / "FlexReg_report.json").read_text())
    assert report["surfaces"]["T2_U.vtk"]["also_moved"].endswith("T2_L_Reg.vtk")


def _grid(path, side=21, spacing=1.0):
    """A flat square mesh, `side` points a row, triangulated."""
    import vtk

    plane = vtk.vtkPlaneSource()
    plane.SetOrigin(0, 0, 0)
    plane.SetPoint1((side - 1) * spacing, 0, 0)
    plane.SetPoint2(0, (side - 1) * spacing, 0)
    plane.SetResolution(side - 1, side - 1)
    triangles = vtk.vtkTriangleFilter()
    triangles.SetInputConnection(plane.GetOutputPort())
    triangles.Update()
    writer = vtk.vtkPolyDataWriter()
    writer.SetFileName(str(path))
    writer.SetInputData(triangles.GetOutput())
    writer.Write()
    return str(path)


def test_a_drawn_curve_fills_its_inside_and_nothing_outside(tmp_path):
    from vtk.util.numpy_support import vtk_to_numpy

    surface = pipeline.read_surface(_grid(tmp_path / "grid.vtk"))
    points = vtk_to_numpy(surface.GetPoints().GetData())
    # A square from 5 to 15 mm on a 0-20 mm sheet, in the frame the surface is
    # held in (read_surface flips x and y).
    corners = [(5, 5), (15, 5), (15, 15), (5, 15)]
    outline = [[-x, -y, 0.0] for x, y in corners]

    pipeline.draw_patch(surface, outline, [-10.0, -10.0, 0.0], 2)

    labels = vtk_to_numpy(surface.GetPointData().GetArray("Butterfly2"))
    x, y = -points[:, 0], -points[:, 1]
    inside = (x > 6.5) & (x < 13.5) & (y > 6.5) & (y < 13.5)
    outside = (x < 3.5) | (x > 16.5) | (y < 3.5) | (y > 16.5)
    assert labels[inside].min() == 1
    assert labels[outside].max() == 0


def _curve_run(tmp_path, curve, middle, **extra):
    source = _grid(tmp_path / "grid.vtk")
    return sadt_flexreg.run(surfaces=source, output_dir=tmp_path / "out", mode="Curve",
                            curve=json.dumps(curve), middle_point=middle, **extra)


def test_a_sparse_curve_given_by_its_corners_fills_only_its_inside(tmp_path):
    """24 mm sides, four points: the outline is sampled by distance, not by fifths."""
    from vtk.util.numpy_support import vtk_to_numpy

    surface = pipeline.read_surface(_grid(tmp_path / "grid.vtk", side=41))
    points = vtk_to_numpy(surface.GetPoints().GetData())
    corners = [(8, 8), (32, 8), (32, 32), (8, 32)]
    pipeline.draw_patch(surface, [[-x, -y, 0.0] for x, y in corners], [-20.0, -20.0, 0.0], 1)

    labels = vtk_to_numpy(surface.GetPointData().GetArray("Butterfly1"))
    x, y = -points[:, 0], -points[:, 1]
    assert labels[(x > 9.5) & (x < 30.5) & (y > 9.5) & (y < 30.5)].min() == 1
    assert labels[(x < 6.5) | (x > 33.5) | (y < 6.5) | (y > 33.5)].max() == 0


def test_a_middle_point_outside_the_curve_is_refused(tmp_path):
    corners = [(5, 5), (15, 5), (15, 15), (5, 15)]
    with pytest.raises(ToolInputError, match="not closed"):
        _curve_run(tmp_path, [[-x, -y, 0.0] for x, y in corners], "-18,-18,0")


def test_a_curve_of_too_many_points_is_refused(tmp_path):
    with pytest.raises(ToolInputError, match="2000"):
        sadt_flexreg.run(surfaces=tmp_path / "absent", output_dir=tmp_path / "out",
                         mode="Curve", curve=json.dumps([[0, 0, 0]] * 2001),
                         middle_point="0,0,0")


@pytest.mark.parametrize("curve, middle", [
    ("[[0, 0, 0], [1, 0, 0], [0, NaN, 0]]", "0,0,0"),
    ("[[0, 0, 0], [1, 0, Infinity], [0, 1, 0]]", "0,0,0"),
    ("[[0, 0, 0], [1, 0, 0], [0, 1, 0]]", "nan,0,0"),
    ("[[0, 0, 0], [1, 0, 0], [0, 1, 0]]", "0,inf,0"),
])
def test_a_non_finite_curve_or_middle_point_is_refused(tmp_path, curve, middle):
    with pytest.raises(ToolInputError, match="finite"):
        sadt_flexreg.run(surfaces=tmp_path / "absent", output_dir=tmp_path / "out",
                         mode="Curve", curve=curve, middle_point=middle)


@pytest.mark.parametrize("suffix", ["../x", "a/b", "a\\b", "..", "_..x", ""])
def test_an_output_suffix_that_leaves_the_output_folder_is_refused(tmp_path, suffix):
    with pytest.raises(ToolInputError, match="output_suffix"):
        sadt_flexreg.run(surfaces=tmp_path / "absent", output_dir=tmp_path / "out",
                         mode="Patch", output_suffix=suffix)


def test_also_move_with_a_folder_of_surfaces_is_refused(tmp_path):
    for name in ("a", "b"):
        _write_surface(tmp_path / "in" / (name + ".vtk"))
    lower = _write_surface(tmp_path / "lower.vtk")
    reference = pipeline.read_surface(_write_surface(tmp_path / "ref.vtk"))
    array = numpy_to_vtk(np.ones(4, dtype=np.int32), deep=True)
    array.SetName(pipeline.BUTTERFLY_ARRAY)
    reference.GetPointData().AddArray(array)
    pipeline.write_surface(reference, str(tmp_path / "ref.vtk"))
    with pytest.raises(ToolInputError, match="also_move"):
        sadt_flexreg.run(surfaces=tmp_path / "in", output_dir=tmp_path / "out",
                         mode="Register", reference=tmp_path / "ref.vtk",
                         also_move=lower)


def test_the_union_takes_every_patch_present_whatever_the_gaps(tmp_path):
    from vtk.util.numpy_support import vtk_to_numpy

    surface = pipeline.read_surface(_write_surface(tmp_path / "in.vtk"))

    def add(name, values):
        array = numpy_to_vtk(np.array(values, dtype=np.int32), deep=True)
        array.SetName(name)
        surface.GetPointData().AddArray(array)

    # No Butterfly1 at all: the union is still rebuilt, and a stale one replaced.
    add("Butterfly", [1, 1, 1, 1])
    add("Butterfly3", [0, 0, 1, 0])
    pipeline.merge_patches(surface)
    union = vtk_to_numpy(surface.GetPointData().GetArray("Butterfly"))
    assert union.tolist() == [0, 0, 1, 0]

    # Butterfly1 present, Butterfly2 missing: Butterfly3 still counts.
    add("Butterfly1", [1, 0, 0, 0])
    pipeline.merge_patches(surface)
    union = vtk_to_numpy(surface.GetPointData().GetArray("Butterfly"))
    assert union.tolist() == [1, 0, 1, 0]


def test_a_curve_too_long_or_too_large_is_refused():
    from sadt_flexreg import _parse_curve, MAX_CURVE_CHARS
    from sadt_flexreg.errors import ToolInputError
    huge = json.dumps([[0.0, 0.0, 0.0], [600.0, 0.0, 0.0], [0.0, 600.0, 0.0]])
    with pytest.raises(ToolInputError, match="mm long"):
        _parse_curve(huge, "1,1,0")
    with pytest.raises(ToolInputError, match="characters long"):
        _parse_curve(" " * (MAX_CURVE_CHARS + 1), "1,1,0")
