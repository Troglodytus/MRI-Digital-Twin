# MRI Digital Twin

Version 0.1 — local interactive scanner geometry viewer, the foundation of a research MRI simulator.

## Run on Windows (PowerShell)

Use the existing Python 3.13 virtual environment:

```powershell
.\.venv\Scripts\Activate.ps1
python main.py
```

If dependencies are missing:

```powershell
python -m pip install numpy scipy nibabel pyvista pyvistaqt PyQt6 pytest
```

Run geometry and import tests:

```powershell
python -m pytest -q
```

## Initial scene

- 3 T B0 along +z; 600 mm schematic bore diameter.
- 160 mm diameter water sphere at isocentre.
- 16 equally spaced circular receive filaments, 240 mm ring diameter and 36 mm individual loop diameter. Each loop is tangent to the ring and has an inward-facing normal; channel 1 is on +x.
- Rotate, pan, zoom, switch anatomical camera views, toggle bore/coil/phantom visibility and labels, select individual channels.
- The display uses mm; geometry and future physics use SI metres, seconds and tesla.
- The displayed 500 mm bore length is schematic, not an engineering specification.

## Model import

- STL, OBJ, PLY, VTP and single-dataset VTK meshes. Choose source units (mm, cm or m). Scale is preserved; bounding-box centre is translated to isocentre. Imported models replace the water sphere in the viewer.
- Single real-valued 3D NIfTI (.nii/.nii.gz) volumes. The viewer preserves spacing and orthogonal/oblique affine orientation, reorients voxel axes to canonical RAS without interpolation, and translates the volume centre to isocentre. Unknown NIfTI units are assumed mm and reported. Sheared affines and 4D images are rejected with an error. Volume opacity is a visualization setting, not a physical property.
- The importer retains the original affine in mm and the display translation; no tissue parameters are inferred. Models are loaded locally, not uploaded.

**Do not commit patient data or large imaging files to this public repository.** Store them outside the repo. Imported surface meshes are not yet voxelized.

## Code layout

- `mri_twin/geometry.py`: immutable physical geometry, water material assumptions and oriented coil paths.
- `mri_twin/importers.py`: mesh and NIfTI loading.
- `mri_twin/viewer.py`: Qt and VTK desktop viewer.
- `tests/`: geometry and import regression tests.

## Scope and limitations

Geometry only: no B0 field solver, B1 sensitivity calculation, RF transmission, Bloch simulation, acquisition or reconstruction yet. The B0 arrow is a direction indicator. Copper tube rendering represents an idealized filament, not a tuned RF coil. Water relaxation constants are illustrative. No collision/clearance solver; the viewer only warns on a conservative transverse bounding-box check.

Next step: calculate per-channel 3D vector fields and complex receive sensitivity maps using the oriented coil paths, with analytical circular-loop and rotational symmetry validation.
