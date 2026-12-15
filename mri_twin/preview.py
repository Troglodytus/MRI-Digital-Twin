"""CPU reference preview: ideal spoiled Cartesian GRE, quasi-static Rx fields.

Not a time-stepped Bloch, full-wave, or validated scanner model.
"""
from dataclasses import asdict
import json
import shutil
import tempfile
from pathlib import Path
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


def resource_estimate(p,s):
    n=int(np.prod(p.matrix,dtype=np.int64))
    e=len(p.te_ms); c=s.receive.channels
    # Raw, sensitivities, combined complex, magnitude, phase and tissue labels.
    disk=n*(8*c*(e+1)+16*e+1)
    # Conservative working set estimate for one coil, one tissue FFT and one echo.
    ram=n*100+128*2**20
    return disk,ram


def validate_preview(p,h,s):
    t=timing(p,h)
    if t["errors"]: raise ValueError("\n".join(t["errors"]))
    if not 0<=s.phantom.inner_radius_m<s.phantom.radius_m:
        raise ValueError("Inner sphere must be smaller than outer sphere.")
    for f,c,pc in zip(p.fov_mm,p.center_mm,s.phantom.center_m):
        if f/2-abs(c-pc*1000)<s.phantom.radius_m*1000:
            raise ValueError("Phantom extends outside FOV; run localizer or enlarge FOV.")
    disk,ram=resource_estimate(p,s)
    free=shutil.disk_usage(tempfile.gettempdir()).free
    if disk+256*2**20>free:
        raise ValueError(f"Insufficient temporary disk space: need {disk/2**30:.2f} GiB plus reserve, {free/2**30:.2f} GiB free.")
    try:
        import psutil
        available=psutil.virtual_memory().available
        if ram>available*.85:
            raise ValueError(f"Estimated working RAM {ram/2**30:.2f} GiB exceeds available memory budget ({available*.85/2**30:.2f} GiB).")
    except ImportError:
        pass
    return t


class Acquisition(dict):
    """Owns temporary memory-mapped arrays; keep this object alive while using them."""
    def __init__(self):
        super().__init__()
        self._tmp=tempfile.TemporaryDirectory(prefix="mri_twin_")
    def allocate(self,key,shape,dtype):
        a=np.lib.format.open_memmap(Path(self._tmp.name)/(key+".npy"),mode="w+",dtype=dtype,shape=shape)
        self[key]=a
        return a
    def close(self):
        for a in self.values():
            if isinstance(a,np.memmap) and not a._mmap.closed:
                a.flush(); a._mmap.close()
        self.clear()
        self._tmp.cleanup()
    def __del__(self):
        try: self.close()
        except Exception: pass


def tissue_parameters(s,h):
    q=s.phantom
    df=h.uniform_b0_offset_hz-h.carrier_offset_hz
    tissues=[dict(label=1,name="water",pd=q.proton_density,t1_s=q.t1_s,
                  t2_s=q.t2_s,t2star_s=q.t2_s,offset_hz=df)]
    if q.inner_radius_m>0:
        tissues.append(dict(label=2,name="fat-like",pd=q.fat_proton_density,t1_s=q.fat_t1_s,
                      t2_s=q.fat_t2_s,t2star_s=q.fat_t2star_s,
                      offset_hz=df+q.fat_shift_ppm*1e-6*h.larmor_hz))
    return tissues


def tissue_signal(p,t,time_s):
    """Instantaneous rotation equivalent hard pulse, ideal spoiled steady state.
    Effective T2* models unresolved dephasing; no explicit microscopic B0 distribution.
    """
    df=t["offset_hz"]
    angle=np.deg2rad(p.flip_deg)
    detune=2*np.pi*df*p.rf_ms*1e-3
    theta=np.hypot(angle,detune)
    ux,uz=angle/theta,detune/theta
    rzz=np.cos(theta)+uz**2*(1-np.cos(theta))
    excitation=ux*np.sin(theta)+1j*ux*uz*(1-np.cos(theta))
    e1=np.exp(-p.tr_ms*1e-3/t["t1_s"])
    mz=(1-e1)/(1-e1*rzz)*t["pd"]
    elapsed=np.asarray(time_s)-p.rf_ms*.5e-3
    return mz*excitation*np.exp(-elapsed/t["t2star_s"]+2j*np.pi*df*elapsed)


def acquire(p,h,s=None,progress=lambda x:None):
    s=s or Scanner()
    t=validate_preview(p,h,s)
    axes=grid_axes(p)
    shape=tuple(p.matrix); nc=s.receive.channels; ne=len(p.te_ms)
    tissues=tissue_parameters(s,h)
    out=Acquisition()
    try:
        labels=out.allocate("tissue_labels",shape,np.uint8)
        # Work in slabs, never construct a full float64 XYZ grid.
        slab=max(1,min(shape[2],262144//(shape[0]*shape[1])))
        for z in range(0,shape[2],slab):
            sl=slice(z,min(z+slab,shape[2]))
            xyz=np.stack(np.meshgrid(axes[0],axes[1],axes[2][sl],indexing="ij"),axis=-1)*1e-3
            labels[:,:,sl]=s.phantom.tissue_labels(xyz)
        sens=out.allocate("receive_sensitivity",(nc,*shape),np.complex64)
        scale=0.
        for i,loop in enumerate(s.receive.loops()):
            for z in range(0,shape[2],slab):
                sl=slice(z,min(z+slab,shape[2]))
                xyz=np.stack(np.meshgrid(axes[0],axes[1],axes[2][sl],indexing="ij"),axis=-1)*1e-3
                mask=labels[:,:,sl]!=0
                # Full FOV map except an exclusion tube around the singular ideal filament.
                r=xyz.reshape(-1,3)-np.asarray(loop.center_m)
                axial=r@np.asarray(loop.normal)
                radial=np.linalg.norm(r-axial[:,None]*np.asarray(loop.normal),axis=1)
                valid=np.hypot(radial-loop.radius_m,axial)>0.0012
                b=loop_field(xyz.reshape(-1,3)[valid],loop)
                values=np.zeros(len(r),np.complex64)
                values[valid]=(b[:,0]-1j*b[:,1])/2
                values=values.reshape(xyz.shape[:-1])
                sens[i,:,:,sl]=values
                if mask.any(): scale=max(scale,float(np.abs(values[mask]).max()))
            progress(int(30*(i+1)/nc))
        if scale<=0:raise ValueError("No nonzero receive field inside FOV.")
        denom=np.zeros(shape,np.float32)
        for c in range(nc):
            sens[c]/=scale
            denom+=np.abs(sens[c])**2
        sens.flush()
        raw=out.allocate("kspace",(ne,nc,*shape),np.complex64)
        combined=out.allocate("complex_image",(ne,*shape),np.complex64)
        combined[:]=0
        adc_times=np.empty((ne,shape[0]),np.float64)
        polarity_list=[]
        for e,te in enumerate(p.te_ms):
            polarity=-1 if p.readout=="Bipolar" and e%2 else 1
            adc_times[e]=te*1e-3+polarity*(np.arange(shape[0])-shape[0]//2)*t["dwell_s"]
            polarity_list.append(polarity)
        weights=[[tissue_signal(p,tissue,adc_times[e]).astype(np.complex64) for e in range(ne)] for tissue in tissues]
        # One coil and one tissue transform at a time; accumulate their complex
        # signals before reconstruction. Distinct chemical shifts during ADC
        # yield readout displacement with opposite sign on bipolar echoes.
        for c in range(nc):
            for j,tissue in enumerate(tissues):
                base=fftshift(fftn(ifftshift(sens[c]*(labels==tissue["label"]))))
                for e in range(ne):
                    contribution=base*weights[j][e][:,None,None]
                    if j==0:raw[e,c]=contribution
                    else:raw[e,c]+=contribution
                del base,contribution
            for e in range(ne):
                image=fftshift(ifftn(ifftshift(raw[e,c])))
                combined[e]+=np.conj(sens[c])*image
                del image
            progress(30+int(60*(c+1)/nc))
        mag=out.allocate("magnitude",(ne,*shape),np.float32)
        phase=out.allocate("phase_rad",(ne,*shape),np.float32)
        for e in range(ne):
            np.divide(combined[e],denom,out=combined[e],where=denom>1e-12)
            combined[e][denom<=1e-12]=0
            mag[e]=np.abs(combined[e]); phase[e]=np.angle(combined[e])
        affine=np.eye(4); affine[:3,:3]=np.diag(p.voxel_mm)
        affine[:3,3]=[axis[0] for axis in axes]
        out.update(adc_time_from_rf_center_s=adc_times,readout_polarity=np.asarray(polarity_list),
            receive_scale_t_per_a=np.array(scale),affine_mm=affine,te_ms=np.asarray(p.te_ms),
            metadata=np.array(json.dumps({"protocol":asdict(p),"hardware":asdict(h),
            "phantom":asdict(s.phantom),"tissues":tissues,
            "model":"ideal spoiled GRE; single fat peak; empirical T2star; magnetostatic receive; normalized arbitrary units; no noise; canonical kx order",
            "array_axes":"echo,coil,x,y,z; image echo,x,y,z; centered FFT",
            "receive_map":"shared maximum within object; excluded within 1.2 mm of ideal filament; no loading",
            "phase":"Mplus=Mx+iMy; positive phase for positive frequency offset"})))
        for a in out.values():
            if isinstance(a,np.memmap):a.flush()
        progress(100)
        return out
    except BaseException:
        out.close()
        raise


def save_result(path,result):
    np.savez(path,**result)
