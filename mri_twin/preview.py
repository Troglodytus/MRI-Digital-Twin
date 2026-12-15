"""CPU reference preview: ideal spoiled Cartesian GRE, quasi-static Rx fields.

Not a time-stepped Bloch, full-wave, or validated scanner model.
"""
from dataclasses import asdict
import json
import numpy as np
from scipy.special import ellipk, ellipe
from scipy.fft import fftn, ifftn, fftshift, ifftshift
from .geometry import Scanner
from .protocol import GAMMA_HZ_T, timing


def loop_field(points,loop):
    """Circular filament magnetic vector field [T/A], exact magnetostatic solution."""
    n=np.array(loop.normal)
    r=np.asarray(points)-loop.center_m
    z=r@n
    radial=r-z[:,None]*n
    rho=np.linalg.norm(radial,axis=1)
    a=loop.radius_m
    mu0=4*np.pi*1e-7
    out=np.zeros_like(r,dtype=float)
    axis=rho<1e-10
    out[axis]=((mu0*a*a)/(2*(a*a+z[axis]**2)**1.5))[:,None]*n
    q=~axis
    R=rho[q]; Z=z[q]
    d=(a-R)**2+Z**2
    if np.any(d<1e-18):
        raise ValueError("Sample intersects ideal coil filament.")
    root=np.sqrt((a+R)**2+Z**2)
    m=np.clip(4*a*R/root**2,0,1-1e-15)
    K,E=ellipk(m),ellipe(m)
    bz=mu0/(2*np.pi*root)*(K+(a*a-R*R-Z*Z)/d*E)
    br=mu0*Z/(2*np.pi*R*root)*(-K+(a*a+R*R+Z*Z)/d*E)
    out[q]=bz[:,None]*n+br[:,None]*radial[q]/R[:,None]
    return out


def grid_axes(p):
    return [(np.arange(n)-n//2)*f/n+c for n,f,c in zip(p.matrix,p.fov_mm,p.center_mm)]


def validate_preview(p,h,s):
    t=timing(p,h)
    if t["errors"]: raise ValueError("\n".join(t["errors"]))
    if np.prod(p.matrix,dtype=np.int64)*len(p.te_ms)*s.receive.channels > 24_000_000:
        raise ValueError("Preview memory limit: reduce matrix/echo count (try 64³).")
    # FFT of a cropped object is not a physical simulation of aliasing.
    for f,c,pc in zip(p.fov_mm,p.center_mm,s.phantom.center_m):
        if f/2-abs(c-pc*1000)<s.phantom.radius_m*1000:
            raise ValueError("Water sphere extends outside FOV; run localizer or enlarge FOV.")
    return t


def acquire(p,h,s=None,progress=lambda x:None):
    s=s or Scanner()
    t=validate_preview(p,h,s)
    axes=grid_axes(p)
    grid=np.stack(np.meshgrid(*axes,indexing="ij"),axis=-1)*1e-3
    mask=s.phantom.contains(grid)
    points=grid[mask]
    shape=tuple(p.matrix)
    nc=s.receive.channels
    sensitivity=np.zeros((nc,*shape),np.complex64)
    for i,loop in enumerate(s.receive.loops()):
        b=loop_field(points,loop)
        # Explicit convention: M+=Mx+iMy and reception multiplies by (Bx-iBy)/2.
        sensitivity[i][mask]=(b[:,0]-1j*b[:,1])/2
        progress(int(30*(i+1)/nc))
    scale=float(np.max(np.abs(sensitivity)))
    if scale<=0: raise ValueError("No nonzero receive field inside FOV.")
    sens=sensitivity/scale
    del sensitivity
    denom=np.sum(np.abs(sens)**2,axis=0)
    raw=np.empty((len(p.te_ms),nc,*shape),np.complex64)
    adc_times=np.empty((len(p.te_ms),shape[0]),np.float64)
    polarity_list=[]
    combined=np.empty((len(p.te_ms),*shape),np.complex64)
    df=h.uniform_b0_offset_hz-h.carrier_offset_hz
    # Rectangular RF rotation around effective rotating-frame field; phase
    # reference is chosen so on-resonance transverse excitation is real.
    angle=np.deg2rad(p.flip_deg)
    detune=2*np.pi*df*p.rf_ms*1e-3
    theta=np.hypot(angle,detune)
    ux,uz=angle/theta,detune/theta
    rzz=np.cos(theta)+uz**2*(1-np.cos(theta))
    excitation=ux*np.sin(theta)+1j*ux*uz*(1-np.cos(theta))
    e1=np.exp(-p.tr_ms*1e-3/s.phantom.t1_s)
    mz=(1-e1)/(1-e1*rzz)*s.phantom.proton_density
    # Base Cartesian k-space: normalized receive sensitivity, arbitrary signal units.
    base=np.empty((nc,*shape),np.complex64)
    for c in range(nc):
        base[c]=fftshift(fftn(ifftshift(sens[c])))
    for e,te in enumerate(p.te_ms):
        polarity=-1 if p.readout=="Bipolar" and e%2 else 1
        kx=np.arange(shape[0])-shape[0]//2
        time_s=te*1e-3+polarity*kx*t["dwell_s"]
        adc_times[e]=time_s
        polarity_list.append(polarity)
        # Decay and off-resonance during ADC, relative to hard pulse end for phase.
        weight=mz*excitation*np.exp(-time_s/s.phantom.t2_s+2j*np.pi*df*(time_s-p.rf_ms*.5e-3))
        acc=np.zeros(shape,np.complex64)
        for c in range(nc):
            raw[e,c]=base[c]*weight[:,None,None]
            image=fftshift(ifftn(ifftshift(raw[e,c])))
            acc+=np.conj(sens[c])*image
        combined[e]=np.divide(acc,denom,out=np.zeros_like(acc),where=denom>1e-12)
        progress(30+int(70*(e+1)/len(p.te_ms)))
    affine=np.eye(4); affine[:3,:3]=np.diag(p.voxel_mm)
    affine[:3,3]=[axis[0] for axis in axes]
    return dict(kspace=raw,complex_image=combined,magnitude=np.abs(combined),phase_rad=np.angle(combined),
                adc_time_from_rf_center_s=adc_times,readout_polarity=np.asarray(polarity_list),receive_sensitivity=sens,
                receive_scale_t_per_a=np.array(scale),affine_mm=affine,
                te_ms=np.asarray(p.te_ms),
                metadata=np.array(json.dumps({"protocol":asdict(p),"hardware":asdict(h),
                 "model":"ideal spoiled GRE; magnetostatic receive; normalized arbitrary units; no noise; canonical kx order",
                 "array_axes":"echo,coil,x,y,z; image echo,x,y,z; centered FFT"})))


def save_result(path,result):
    np.savez(path,**result)
