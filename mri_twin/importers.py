"""Load local models without guessing tissue properties.

Viewer coordinates are millimetres. Original NIfTI affine and source units
are retained in the result. Import placement is a separate translation.
"""
from dataclasses import dataclass
from pathlib import Path
import numpy as np
import nibabel as nib
import pyvista as pv


@dataclass
class ImportedModel:
    dataset: pv.DataSet
    name: str
    kind: str
    description: str
    original_affine_mm: np.ndarray | None = None
    translation_mm: np.ndarray | None = None
    clim: tuple[float, float] | None = None


def load_mesh(path: str | Path, unit: str = "mm") -> ImportedModel:
    path = Path(path)
    factor = {"mm": 1., "cm": 10., "m": 1000.}[unit]
    mesh = pv.read(str(path))
    if not isinstance(mesh, pv.DataSet) or mesh.n_points == 0:
        raise ValueError("Expected a non-empty single mesh dataset.")
    mesh = mesh.extract_surface() if not isinstance(mesh, pv.PolyData) else mesh.copy()
    mesh.points = np.asarray(mesh.points, dtype=float) * factor
    if not np.isfinite(mesh.points).all():
        raise ValueError("Mesh contains non-finite coordinates.")
    offset = -np.asarray(mesh.center)
    mesh.points = mesh.points + offset
    return ImportedModel(mesh, path.name, "mesh",
        f"Surface mesh • source units: {unit} • bounding box centred",
        translation_mm=offset)


def load_nifti(path: str | Path) -> ImportedModel:
    path = Path(path)
    source = nib.load(str(path))
    if len(source.shape) != 3 or min(source.shape) < 2:
        raise ValueError("Select a single 3D NIfTI volume (not 2D or 4D).")
    if np.iscomplexobj(source.dataobj) or np.issubdtype(source.get_data_dtype(), np.complexfloating):
        raise ValueError("Complex NIfTI data must be converted to a real-valued volume first.")
    unit = source.header.get_xyzt_units()[0]
    factor = {"mm": 1., "meter": 1000., "micron": 0.001, "unknown": 1.}.get(unit)
    if factor is None:
        raise ValueError(f"Unsupported NIfTI spatial units: {unit}")
    affine_mm = source.affine.copy()
    affine_mm[:3, :] *= factor
    # Reorient axes without interpolating the data; retain oblique orientation.
    image = nib.as_closest_canonical(source)
    affine = image.affine.copy()
    affine[:3, :] *= factor
    spacing = np.linalg.norm(affine[:3, :3], axis=0)
    if not np.isfinite(affine).all() or np.any(spacing <= 0):
        raise ValueError("Invalid NIfTI affine.")
    direction = affine[:3, :3] / spacing
    if not np.allclose(direction.T @ direction, np.eye(3), atol=1e-5):
        raise ValueError("Sheared NIfTI affine: resample to an orthogonal grid before import.")
    data = image.get_fdata(dtype=np.float32)
    finite = np.isfinite(data)
    if not finite.any():
        raise ValueError("NIfTI contains no finite intensities.")
    data[~finite] = 0
    foreground = data[data != 0]
    if foreground.size == 0:
        raise ValueError("NIfTI contains no non-zero intensities.")
    lo, hi = np.percentile(foreground, [1, 99])
    # Include zero for positive-only scans to make zero background transparent.
    lo = min(0., float(lo))
    hi = float(hi)
    if hi <= lo:
        hi = lo + max(1., abs(lo) * 0.01)
    center_index = (np.array(data.shape) - 1) / 2
    center_mm = affine[:3, :3] @ center_index + affine[:3, 3]
    grid = pv.ImageData(dimensions=data.shape, spacing=tuple(spacing),
                        origin=tuple(affine[:3, 3] - center_mm),
                        direction_matrix=direction)
    grid.point_data["intensity"] = data.ravel(order="F")
    note = " (unknown source units assumed mm)" if unit == "unknown" else ""
    return ImportedModel(grid, path.name, "volume",
        f"3D NIfTI {data.shape} • {spacing[0]:.2f} × {spacing[1]:.2f} × {spacing[2]:.2f} mm • RAS axes; centred{note}",
        original_affine_mm=affine_mm, translation_mm=-center_mm,
        clim=(lo, hi))
