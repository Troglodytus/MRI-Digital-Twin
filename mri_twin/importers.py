"""Load local models without guessing tissue properties.

Viewer coordinates are millimetres. Original NIfTI affine and source units
are retained in the result. Import placement is a separate translation.
"""
from dataclasses import dataclass
from pathlib import Path
from functools import wraps
import re
from threading import RLock
import numpy as np
import nibabel as nib
import pyvista as pv
from nibabel.processing import resample_to_output


@dataclass
class ImportedModel:
    dataset: pv.DataSet
    name: str
    kind: str
    description: str
    original_affine_mm: np.ndarray | None = None
    translation_mm: np.ndarray | None = None
    clim: tuple[float, float] | None = None
    frame: int | None = None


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


_QUATERNION_LOCK=RLock()


def _retry_quaternion(fn):
    """Retry only tiny negative w² roundoff, preserving affine and source file."""
    @wraps(fn)
    def wrapped(*args,**kwargs):
        with _QUATERNION_LOCK:
            try:return fn(*args,**kwargs)
            except ValueError as exc:
                match=re.search(r"w2 should be positive, but (?:is|its)\s+([-+0-9.eE]+)",str(exc))
                if not match:raise
                try:w2=float(match.group(1))
                except ValueError:raise exc
                if not -1e-6<=w2<0:raise
                classes=(nib.Nifti1Header,nib.Nifti2Header)
                original=[cls.quaternion_threshold for cls in classes]
                try:
                    for cls in classes:cls.quaternion_threshold=-1e-6
                    result=fn(*args,**kwargs)
                    if isinstance(result,ImportedModel):
                        result.description+="; tiny qform quaternion roundoff tolerated"
                    return result
                finally:
                    for cls,threshold in zip(classes,original):cls.quaternion_threshold=threshold
    return wrapped


@_retry_quaternion
def nifti_frames(path):
    """Return selectable fourth-axis frame count; singleton trailing axes are allowed."""
    image=nib.load(str(path))
    shape=list(image.shape)
    while len(shape)>3 and shape[-1]==1:shape.pop()
    if len(shape) not in (3,4):
        raise ValueError(f"Unsupported NIfTI dimensions {image.shape}; choose a 3D or 4D image.")
    return shape[3] if len(shape)==4 else 1


@_retry_quaternion
def load_nifti(path: str | Path, frame: int | None = None) -> ImportedModel:
    path=Path(path)
    source=nib.load(str(path))
    shape=list(source.shape)
    while len(shape)>3 and shape[-1]==1:shape.pop()
    if len(shape) not in (3,4) or min(shape[:3])<1:
        raise ValueError(f"Expected 3D spatial NIfTI data; got {source.shape}.")
    if len(shape)==4 and frame is None:
        raise ValueError(f"4D NIfTI with {shape[3]} frames: select a 3D frame.")
    if frame is not None and not 0<=frame<(shape[3] if len(shape)==4 else 1):
        raise ValueError("Selected frame is out of range.")
    if np.issubdtype(source.get_data_dtype(),np.complexfloating):
        raise ValueError("Complex NIfTI: convert to magnitude or a real-valued map first.")
    unit=source.header.get_xyzt_units()[0]
    factor={"mm":1.,"meter":1000.,"micron":.001,"unknown":1.}.get(unit)
    if factor is None:raise ValueError(f"Unsupported spatial units: {unit}")
    affine_mm=source.affine.copy(); affine_mm[:3,:]*=factor
    if not np.isfinite(affine_mm).all() or abs(np.linalg.det(affine_mm[:3,:3]))<1e-12:
        raise ValueError("Invalid or singular NIfTI affine.")
    # Slice the proxy before materializing: never load all echoes/time points.
    index=(slice(None),)*3
    if len(shape)==4:index+=(int(frame),)
    index+=(0,)*(len(source.shape)-len(index))
    data=np.array(source.dataobj[index],dtype=np.float32,copy=True)
    finite=np.isfinite(data)
    if not finite.any():raise ValueError("NIfTI contains no finite intensities.")
    data[~finite]=0
    if not np.any(data):raise ValueError("NIfTI contains no non-zero intensities.")
    image=nib.as_closest_canonical(nib.Nifti1Image(data,affine_mm))
    affine=image.affine.copy()
    spacing=np.linalg.norm(affine[:3,:3],axis=0)
    direction=affine[:3,:3]/spacing
    notes=[]
    if unit=="unknown":notes.append("unknown spatial units assumed mm")
    if not np.allclose(direction.T@direction,np.eye(3),atol=1e-5):
        # VTK ImageData cannot represent shear. Resample explicitly in world
        # coordinates, retaining the original affine for provenance.
        image=resample_to_output(image,voxel_sizes=spacing,order=1,mode="constant",cval=0)
        affine=image.affine.copy()
        spacing=np.linalg.norm(affine[:3,:3],axis=0)
        direction=affine[:3,:3]/spacing
        notes.append("sheared affine resampled to orthogonal RAS grid (linear)")
    data=np.array(image.dataobj,dtype=np.float32,copy=True)
    if not np.isfinite(data).all():data[~np.isfinite(data)]=0
    # A sampled percentile avoids a second full-volume foreground copy.
    flat=data.ravel()
    sample=flat[::max(1,flat.size//1_000_000)]
    foreground=sample[sample!=0]
    if foreground.size==0:foreground=flat[flat!=0]
    if not foreground.size:raise ValueError("No nonzero intensities after resampling.")
    lo,hi=np.percentile(foreground,[1,99]); lo=min(0.,float(lo)); hi=float(hi)
    if hi<=lo:hi=lo+max(1.,abs(lo)*.01)
    center_index=(np.asarray(data.shape)-1)/2
    center_mm=affine[:3,:3]@center_index+affine[:3,3]
    grid=pv.ImageData(dimensions=data.shape,spacing=tuple(spacing),
        origin=tuple(affine[:3,3]-center_mm),direction_matrix=direction)
    grid.point_data["intensity"]=data.ravel(order="F")
    if len(shape)==4:notes.append(f"frame {frame+1}/{shape[3]}")
    if len(source.shape)>len(shape):notes.append("singleton trailing dimensions removed")
    note="; ".join(notes)
    return ImportedModel(grid,path.name,"volume",
        f"3D NIfTI {data.shape} • {spacing[0]:.2f} × {spacing[1]:.2f} × {spacing[2]:.2f} mm • RAS axes; centred"+(f" ({note})" if note else ""),
        original_affine_mm=affine_mm,translation_mm=-center_mm,clim=(lo,hi),frame=frame)
