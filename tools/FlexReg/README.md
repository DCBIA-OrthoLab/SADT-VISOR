# FlexReg

Builds a registration patch on an intraoral surface and registers two timepoints
on it. Two arches are aligned on a REGION the clinician chooses rather than on
the whole mesh: teeth move between timepoints and the palate does not, so
registering on everything drags the result toward whatever moved most.

Ported from `FlexReg_CLI.py` and `FlexReg_Method/` in
SlicerAutomatedDentalTools.

## What moved here, and what did not

| upstream `type` | here | |
|---|---|---|
| `butterfly` | `mode="Patch"` | `patch_index` picks `Butterfly<n>` |
| `icp` | `mode="Register"`, `patch="Palate (butterfly)"` | `also_move` carries the opposing arch |
| `icp_mgl` | `mode="Register"`, `patch="Mucogingival line"` | |
| `curve` | `mode="Curve"` | the outline drawn in Slicer, as `curve` and `middle_point` |
| `delete` | not ported | array bookkeeping, done in the Slicer panel |

`delete` renames `Butterfly<n+1>` down over `Butterfly<n>` and rebuilds the
union: no computation, so the Slicer panel does it itself.

No GPU and no torch. Upstream's propagation called `.cuda()` with no
availability test, which is why the module shipped 191 lines of
`install_pytorch.py`. What it computes is a flood fill on the mesh's vertex
graph; `propagation.py` does it in numpy, on the CPU, and labels the same
vertices as the torch version (checked on the test arches, butterfly and curve,
0 vertices of 116 019 differing). The tool therefore runs on macOS as it does on
Linux.

## Coordinates

A `.vtk` on disk is LPS and Slicer works in RAS. Upstream flipped by (-1, -1, 1)
on read and never undid it, so the file it wrote back was RAS -- invisible while
both ends are Slicer, wrong the moment anything else reads it. Here the flip is
applied on read and again on write, so a mesh leaves in the convention it
arrived in. The `.tfm` is still written in the convention SimpleITK expects.

## Verified

Patch on a real labelled arch (294,260 points): 54,030 points in the patch,
3.4s. Registering that surface onto itself returns the identity exactly --
maximum deviation 0.00e+00 on both rotation and translation.
