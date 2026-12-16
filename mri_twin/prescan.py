"""Repeatable damped active shim in the prescribed emitting-tissue ROI."""
import numpy as np
from .field_model import basis,maps_at,shim_fit
from dataclasses import replace

KEYS=("shim_x_ppm","shim_y_ppm","shim_z_ppm","shim_z2_ppm","shim_xy_ppm")
def roi(p,phantom):
    axes=[np.linspace(c-f/2,c+f/2,25 if i<2 or not p.is_2d else 5) for i,(c,f) in enumerate(zip(p.center_mm,p.fov_mm))]
    xyz=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1)
    pts=xyz[phantom.tissue_labels(xyz*.001)>0]
    if not len(pts):raise ValueError("No tissue in shim ROI.")
    return pts

def measure(p,h,phantom):
    pts=roi(p,phantom); fit,_=shim_fit(p,h,phantom)
    _,post,b1=maps_at(pts,h,fit); residual=post-h.carrier_offset_hz
    return dict(mean_hz=float(residual.mean()),std_hz=float(residual.std()),peak_to_peak_hz=float(np.ptp(residual)),b1_mean=float(b1.mean()),samples=len(pts))

def readiness(stats,std=10.,freq=2.,tx=.03):
    return abs(stats["mean_hz"])<=freq,stats["std_hz"]<=std,abs(stats["b1_mean"]-1)<=tx

def adjust(p,h,phantom,order="Second order",gain=.65):
    if not 0<gain<=1 or order not in ("First order","Second order"):raise ValueError("Invalid adjustment settings.")
    pts=roi(p,phantom);_,field,b1=maps_at(pts,h)
    n=3 if order=="First order" else 5
    a=np.column_stack(basis(*(pts/80).T)[1:n+1]); a-=a.mean(axis=0)
    target=-(field-field.mean())/(h.larmor_hz*1e-6)
    reg=1e-4*np.sqrt(len(pts))
    corr=np.linalg.lstsq(np.vstack([a,reg*np.eye(n)]),np.r_[target,np.zeros(n)],rcond=None)[0]
    vals={k:float(np.clip(getattr(h,k)+gain*d,-20,20)) for k,d in zip(KEYS,corr)}
    updated=replace(h,shim_mode="Off",**vals)
    _,post,_=maps_at(pts,updated)
    vals.update(shim_mode="Off",carrier_offset_hz=float(np.clip(h.carrier_offset_hz+gain*(post.mean()-h.carrier_offset_hz),-100000,100000)),
        b1_scale=float(np.clip(h.b1_scale*(1+gain*(1/max(float(b1.mean()),1e-6)-1)),.05,3)))
    return vals
