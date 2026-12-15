"""Explicitly opt-in PD-weighted intensity proxy; not quantitative tissue mapping."""
from dataclasses import dataclass, field
import numpy as np
from scipy.ndimage import map_coordinates


@dataclass(frozen=True)
class PDVolume:
    data: np.ndarray=field(repr=False,compare=False)
    origin_mm: tuple
    spacing_mm: tuple
    direction: np.ndarray=field(repr=False,compare=False)
    name: str
    scale: float
    t1_s: float
    t2_s: float
    t2star_s: float
    bounds_mm: tuple
    original_affine_mm: tuple
    frame: int | None=None
    kind: str="pd_volume"
    proton_density: float=1.
    inner_radius_m: float=0.
    center_m: tuple=(0.,0.,0.)
    radius_m: float=.08

    @classmethod
    def from_model(cls,model,t1_s,t2_s,t2star_s):
        if not 0<t2star_s<=t2_s or t1_s<=0:
            raise ValueError("Require T1 > 0 and 0 < T2* <= T2.")
        d=model.dataset
        data=np.asarray(d.point_data["intensity"],dtype=np.float32).reshape(d.dimensions,order="F")
        if min(data.shape)<2:
            raise ValueError("PD proxy acquisition requires a 3D source with at least two samples per axis.")
        if data.min()<0:
            raise ValueError("PD proxy requires nonnegative magnitude intensities.")
        # Maximum rather than a clipped percentile preserves relative intensities.
        scale=float(data.max())
        if not np.isfinite(scale) or scale<=0:raise ValueError("No positive PD intensity.")
        spacing=np.asarray(d.spacing); direction=np.asarray(d.direction_matrix)
        origin=np.asarray(d.origin)
        corners=np.array(np.meshgrid(*[[-.5,n-.5] for n in data.shape],indexing="ij")).reshape(3,-1).T
        world=(corners*spacing)@direction.T+origin
        bounds=np.column_stack((world.min(axis=0),world.max(axis=0)))
        return cls(data,tuple(origin),tuple(spacing),direction.copy(),model.name,scale,t1_s,t2_s,t2star_s,
            tuple(tuple(x) for x in bounds),tuple(tuple(x) for x in model.original_affine_mm),model.frame,
            radius_m=float(np.max(np.linalg.norm(world,axis=1))*.001))

    def pd_at(self,points_m):
        index=((np.asarray(points_m)*1000-np.asarray(self.origin_mm))@self.direction)/np.asarray(self.spacing_mm)
        return map_coordinates(self.data,np.moveaxis(index,-1,0),order=1,mode="grid-constant",cval=0,prefilter=False)/self.scale

    def tissue_labels(self,points_m):
        return (self.pd_at(points_m)>0).astype(np.uint8)

    def metadata(self):
        return dict(kind=self.kind,source_name=self.name,frame=self.frame,source_intensity_max=self.scale,
            normalization="nonnegative image intensity / global maximum; relative PD proxy only",
            t1_s=self.t1_s,t2_s=self.t2_s,t2star_s=self.t2star_s,
            origin_mm=self.origin_mm,spacing_mm=self.spacing_mm,direction=self.direction.tolist(),
            original_affine_mm=self.original_affine_mm,bounds_mm=self.bounds_mm)
