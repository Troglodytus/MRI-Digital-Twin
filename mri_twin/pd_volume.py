"""Explicitly opt-in PD-weighted intensity proxy; not quantitative tissue mapping."""
from dataclasses import dataclass, field, replace
from pathlib import Path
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
    fraction_maps: tuple=field(default=(),repr=False,compare=False)
    fraction_paths: tuple=()
    relaxation_maps: tuple=field(default=(),repr=False,compare=False)
    relaxation_sources: tuple=()
    valid_map: np.ndarray | None=field(default=None,repr=False,compare=False)
    valid_pd_fraction: float=1.
    valid_pd_data: np.ndarray | None=field(default=None,repr=False,compare=False)
    map_reference_b0_t: float | None=None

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

    @property
    def heterogeneous(self):return bool(self.fraction_maps)

    def with_tissue_maps(self,model,paths):
        """Load registered CSF, GM, WM probabilities onto the displayed PD grid.
        The source PD image is anatomical planning only in this mode.
        """
        import nibabel as nib
        from nibabel.processing import resample_from_to
        from .importers import _retry_quaternion
        @_retry_quaternion
        def read(path):
            src=nib.load(str(path))
            unit=src.header.get_xyzt_units()[0]
            factor={"mm":1.,"meter":1000.,"micron":.001,"unknown":1.}.get(unit)
            if factor is None:raise ValueError("Unsupported probability map spatial unit.")
            data=np.asarray(src.dataobj,dtype=np.float32)
            while data.ndim>3 and data.shape[-1]==1:data=data[...,0]
            if data.ndim!=3 or not np.isfinite(data).all() or data.min()<-1e-4 or data.max()>1.0001:
                raise ValueError(f"{Path(path).name}: expected finite 3D probabilities between 0 and 1.")
            affine=src.affine.copy();affine[:3]*=factor
            if not np.isfinite(affine).all() or abs(np.linalg.det(affine[:3,:3]))<1e-12:raise ValueError("Invalid tissue affine.")
            return nib.Nifti1Image(np.clip(data,0,1),affine)
        affine=np.eye(4)
        affine[:3,:3]=self.direction@np.diag(self.spacing_mm)
        affine[:3,3]=np.asarray(self.origin_mm)-np.asarray(model.translation_mm)
        arrays=[]
        for path in paths:
            src=read(path)
            if src.shape!=self.data.shape or not np.allclose(src.affine,affine,atol=1e-4):
                src=resample_from_to(src,(self.data.shape,affine),order=1,mode="constant",cval=0)
            a=np.asarray(src.dataobj,dtype=np.float32)
            if not np.any(a>0):raise ValueError(f"No overlapping tissue probabilities in {Path(path).name}.")
            arrays.append(np.clip(a,0,1))
        if len(arrays)!=3:raise ValueError("Provide CSF, GM and WM maps in that order.")
        return replace(self,fraction_maps=tuple(arrays),fraction_paths=tuple(str(Path(x).resolve()) for x in paths))

    def fractions_at(self,points_m):
        index=((np.asarray(points_m)*1000-np.asarray(self.origin_mm))@self.direction)/np.asarray(self.spacing_mm)
        f=np.stack([map_coordinates(a,np.moveaxis(index,-1,0),order=1,mode="grid-constant",cval=0,prefilter=False) for a in self.fraction_maps],axis=-1)
        return f/np.maximum(1.,f.sum(axis=-1,keepdims=True))

    @property
    def quantitative(self):return bool(self.relaxation_maps)

    def with_relaxation_maps(self,model,sources,reference_b0_t=None):
        """Registered T1/R1 and T2*/R2* required; T2/R2 optional.
        Source records contain explicit path, parameter, unit. Convert to seconds.
        """
        import nibabel as nib
        from nibabel.processing import resample_from_to
        from .importers import _retry_quaternion
        if {s["parameter"] for s in sources} not in ({"T1","T2star"},{"T1","T2","T2star"},{"T1","T2"}):
            raise ValueError("Supply T1/R1 and at least one of T2/R2 or T2*/R2*.")
        if len({s["parameter"] for s in sources})!=len(sources):raise ValueError("Duplicate relaxation map.")
        affine=np.eye(4);affine[:3,:3]=self.direction@np.diag(self.spacing_mm)
        affine[:3,3]=np.asarray(self.origin_mm)-np.asarray(model.translation_mm)
        arrays={};valid=self.data>0
        @_retry_quaternion
        def read(spec):
            img=nib.load(str(spec["path"]))
            a=np.asarray(img.dataobj,dtype=np.float32)
            while a.ndim>3 and a.shape[-1]==1:a=a[...,0]
            if a.ndim!=3:raise ValueError("Relaxation maps must be 3D.")
            f={"mm":1.,"meter":1000.,"micron":.001,"unknown":1.}.get(img.header.get_xyzt_units()[0])
            if f is None:raise ValueError("Unsupported NIfTI spatial units.")
            aff=img.affine.copy();aff[:3]*=f
            if not np.isfinite(aff).all() or abs(np.linalg.det(aff[:3,:3]))<1e-12:raise ValueError("Invalid map affine.")
            good=np.isfinite(a)&(a>0)
            a=np.where(good,a,0)
            unit=spec["unit"]
            if unit=="ms":a*=.001
            elif unit=="s^-1":a=np.divide(1.,a,out=np.zeros_like(a),where=good)
            elif unit!="s":raise ValueError("Use s, ms or s^-1.")
            good&=np.isfinite(a)&(a>0)
            a=np.where(good,a,0)
            if a.shape!=self.data.shape or not np.allclose(aff,affine,atol=1e-4):
                target=(self.data.shape,affine)
                weight=np.asarray(resample_from_to(nib.Nifti1Image(good.astype(np.float32),aff),target,order=1).dataobj)
                a=np.asarray(resample_from_to(nib.Nifti1Image(a,aff),target,order=1).dataobj)
                a=np.divide(a,weight,out=np.zeros_like(a),where=weight>.5)
                good=weight>.5
            return a,good
        for spec in sources:
            a,good=read(spec);arrays[spec["parameter"]]=a;valid&=good
        if "T2star" not in arrays:
            # Explicit phenomenological extra decay, calibrated to proxy reference rates.
            extra=max(0.,1/self.t2star_s-1/self.t2_s)
            arrays["T2star"]=np.divide(arrays["T2"],1+extra*arrays["T2"])
        if "T2" in arrays:valid&=arrays["T2"]>=arrays["T2star"]
        else:arrays["T2"]=np.maximum(self.t2_s,arrays["T2star"])
        if not valid.any():raise ValueError("No valid overlapping PD and relaxation values; check registration and units.")
        coverage=float(np.count_nonzero(valid)/max(1,np.count_nonzero(self.data>0)))
        arrays=tuple(np.where(valid,arrays[k],0).astype(np.float32) for k in ("T1","T2","T2star"))
        return replace(self,fraction_maps=(),fraction_paths=(),relaxation_maps=arrays,
            relaxation_sources=tuple(dict(s,path=str(Path(s["path"]).resolve())) for s in sources),
            valid_map=valid.astype(np.float32),valid_pd_fraction=coverage,
            valid_pd_data=np.where(valid,self.data,0).astype(np.float32),map_reference_b0_t=reference_b0_t)

    def relaxation_at(self,points_m):
        index=((np.asarray(points_m)*1000-np.asarray(self.origin_mm))@self.direction)/np.asarray(self.spacing_mm)
        coords=np.moveaxis(index,-1,0)
        w=map_coordinates(self.valid_map,coords,order=1,mode="grid-constant",cval=0,prefilter=False)
        return tuple(np.divide(map_coordinates(a,coords,order=1,mode="grid-constant",cval=0,prefilter=False),
            w,out=np.full_like(w,default),where=w>1e-6) for a,default in zip(self.relaxation_maps,(self.t1_s,self.t2_s,self.t2star_s)))

    def pd_at(self,points_m):
        if self.heterogeneous:return self.fractions_at(points_m)@np.array([1.,.82,.70],np.float32)
        index=((np.asarray(points_m)*1000-np.asarray(self.origin_mm))@self.direction)/np.asarray(self.spacing_mm)
        coords=np.moveaxis(index,-1,0)
        return map_coordinates(self.valid_pd_data if self.quantitative else self.data,coords,order=1,mode="grid-constant",cval=0,prefilter=False)/self.scale

    def tissue_labels(self,points_m):
        if self.heterogeneous:
            f=self.fractions_at(points_m)
            return np.where(f.sum(axis=-1)>0,np.array([1,3,4],np.uint8)[f.argmax(axis=-1)],0).astype(np.uint8)
        return (self.pd_at(points_m)>0).astype(np.uint8)

    def metadata(self):
        return dict(kind=self.kind,source_name=self.name,frame=self.frame,source_intensity_max=self.scale,
            normalization=("tissue probability weighted representative PD; source intensity for planning only" if self.heterogeneous else "nonnegative image intensity / global maximum; relative PD proxy only"),
            tissue_probability_files=[Path(x).name for x in self.fraction_paths],heterogeneous=self.heterogeneous,
            quantitative_relaxation=self.quantitative,relaxation_sources=[dict(s,path=Path(s["path"]).name) for s in self.relaxation_sources],
            t2star_assumption="R2star = R2 + uniform proxy R2prime" if self.quantitative and not any(s["parameter"]=="T2star" for s in self.relaxation_sources) else None,
            valid_pd_fraction=self.valid_pd_fraction,map_reference_b0_t=self.map_reference_b0_t,t2_assumption="max(uniform T2, measured T2*)" if self.quantitative and not any(s["parameter"]=="T2" for s in self.relaxation_sources) else None,
            t1_s=self.t1_s,t2_s=self.t2_s,t2star_s=self.t2star_s,
            origin_mm=self.origin_mm,spacing_mm=self.spacing_mm,direction=self.direction.tolist(),
            original_affine_mm=self.original_affine_mm,bounds_mm=self.bounds_mm)


def discover_icbm_maps(path):
    """Match the exact atlas variant rather than mix symmetric/asymmetric maps."""
    path=Path(path)
    if "mni_icbm152_pd_" not in path.name:return None
    paths=[]
    for tissue in ("csf","gm","wm"):
        candidate=path.with_name(path.name.replace("mni_icbm152_pd_","mni_icbm152_"+tissue+"_",1))
        if not candidate.is_file():
            alt=Path(str(candidate)[:-3]) if str(candidate).endswith(".gz") else Path(str(candidate)+".gz")
            if not alt.is_file():return None
            candidate=alt
        paths.append(str(candidate))
    return paths
